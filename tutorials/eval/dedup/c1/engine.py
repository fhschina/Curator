# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: S101

"""Build profile-specific requests and run or replay C1 evidence validation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from http import HTTPStatus
from pathlib import Path

from jinja2 import Environment, StrictUndefined, Template

from ._policy.action_object_check import action_object_requests, decode_action_object
from ._policy.activity_review import activity_requests, decode_activity, reviewed_row
from ._policy.align_changes import aligned_groups
from ._policy.catalog_grounding import catalog_requests, decode_catalog_grounding, restore_catalog_proof
from ._policy.compact_excerpts import original_request, with_compact_excerpts
from ._policy.counterpart_excerpts import add_counterparts
from ._policy.evidence import audit_citations, bound_response_format, cited_spans
from ._policy.independent_clauses import counterpart_task, decode_counterpart, decode_source, source_tasks
from ._policy.judge_runtime import canonical, orient, post_with_retry, save, sha
from ._policy.local_content_role import content_role_requests, decode_content_role, filter_content_roles
from ._policy.source_profile import profile_for
from ._policy.typed_witnesses import incomplete

ROOT = Path(__file__).resolve().parent
INFERENCE = json.loads((ROOT / "frozen/inference.json").read_text())
REQUEST_KEYS = ("task_id", "review_id", "dataset", "repeat", "swapped", "seed", "request_sha256")

_PROFILE_DIRS = {
    "general": ROOT / "profiles/general",
    "single_local_edit": ROOT / "profiles/local",
    "catalog_form": ROOT / "profiles/catalog",
    "separate_prose_passages": ROOT,
}
_LABEL_WITH_ROWS = {"single_local_edit", "separate_prose_passages"}
SOURCE_PROMPT = (ROOT / "frozen/source_reading.jinja").read_text()
COUNTERPART_PROMPT = (ROOT / "frozen/counterpart_check.jinja").read_text()
ACTIVITY_PROMPT = (ROOT / "frozen/activity_review.jinja").read_text()
ACTION_OBJECT_PROMPT = (ROOT / "frozen/action_object_check.jinja").read_text()
CATALOG_PROMPT = (ROOT / "frozen/catalog_grounding.jinja").read_text()
CONTENT_ROLE_PROMPT = (ROOT / "frozen/local_content_role.jinja").read_text()


@dataclass(frozen=True)
class Profile:
    system: str
    pair: Template
    response_format: dict


@lru_cache(maxsize=len(_PROFILE_DIRS))
def _load_profile(name: str) -> Profile:
    frozen = _PROFILE_DIRS[name] / "frozen"
    # These templates render plain-text prompts and retain the literal source.
    env = Environment(undefined=StrictUndefined, autoescape=False)  # noqa: S701
    return Profile(
        env.from_string((frozen / "system.jinja").read_text()).render(),
        env.from_string((frozen / "pair.jinja").read_text()),
        json.loads((frozen / "response_format.json").read_text()),
    )


def build_tasks(item: dict, dataset: str, repeats: int) -> list[dict]:
    """Render both display orders while tying each pair of orders to the same seed."""
    rid = item["review_id"]
    profile = profile_for(item["text_a"], item["text_b"])
    config = _load_profile(profile)
    tasks = []
    for swapped in (False, True):
        pair = orient(item, swapped)
        label_with_rows = profile in _LABEL_WITH_ROWS
        spans = cited_spans(pair, not label_with_rows, label_with_rows)
        citations = {span["id"]: span for options in spans.values() for span in options}
        typed = profile == "separate_prose_passages"
        context = {}
        if typed:
            context["change_groups"] = add_counterparts(pair, aligned_groups(pair, **spans))
        prompt = config.pair.render(**pair, **spans, **context)
        response_format = bound_response_format(config.response_format, citations)
        if typed:
            fields = response_format["json_schema"]["schema"]["properties"]
            needs_review = incomplete(pair)
            fields["review"]["enum"] = [needs_review]
            if needs_review:
                for side in "ab":
                    for witness in fields[f"witnesses_{side}"]["properties"].values():
                        witness["enum"] = ["none"]
        for repeat in range(1, repeats + 1):
            seed = int(sha(f"{INFERENCE['seed_namespace']}:{rid}:{repeat}")[:8], 16) % 2147483647
            request = {
                "model": INFERENCE["model"],
                "messages": [{"role": "system", "content": config.system}, {"role": "user", "content": prompt}],
                **INFERENCE["parameters"],
                "seed": seed,
                "response_format": response_format,
            }
            task = {
                **pair,
                "citations": citations,
                "source_profile": profile,
                "task_id": f"{rid}-r{repeat}-{'ba' if swapped else 'ab'}",
                "dataset": dataset,
                "repeat": repeat,
                "swapped": swapped,
                "seed": seed,
                "request": request,
                "request_sha256": sha(json.dumps(request, sort_keys=True, ensure_ascii=False)),
            }
            tasks.append(with_compact_excerpts(task))
    return tasks


def decode(task: dict, body: dict, attempts: list[dict]) -> dict:
    last = attempts[-1]
    parsed, finish, notes = None, None, []
    if "network_error" in last:
        errors = ["request_failure:" + last["network_error"]]
    elif last["http_status"] != HTTPStatus.OK:
        errors = [f"request_failure:http_{last['http_status']}"]
    else:
        assert last["response"] == body
        errors = []
        try:
            choice = body["choices"][0]
            finish = choice["finish_reason"]
            parsed, errors, notes = audit_citations(choice["message"]["content"], task)
            if finish != "stop":
                errors.append("finish_reason:" + str(finish))
        except (TypeError, KeyError, IndexError) as exc:
            errors.append("invalid_response_envelope:" + str(exc))
    keep = parsed.get("keep") if parsed else None
    decision = canonical(keep, task["swapped"])
    return {
        **{k: task[k] for k in REQUEST_KEYS},
        "response": body,
        "attempts": attempts,
        "parsed": parsed,
        "finish_reason": finish,
        "audit_errors": errors,
        "audit_notes": notes,
        "valid": not errors,
        "canonical": decision,
        "effective_canonical": decision if not errors else canonical("review"),
    }


def evaluate(task: dict, endpoint: str, output: Path) -> dict:
    response, _, attempts = post_with_retry(endpoint, task["request"])
    primary = decode(task, response, attempts)
    task = original_request(task)
    checks = {}
    for side, probe in source_tasks(task, primary, SOURCE_PROMPT).items():
        response, _, attempts = post_with_retry(endpoint, probe["request"])
        checks[side] = decode_source(probe, response, attempts)
    request = counterpart_task(task, checks, COUNTERPART_PROMPT)
    verified = None
    if request is not None:
        response, _, attempts = post_with_retry(endpoint, request["request"])
        verified = decode_counterpart(request, response, attempts)
    catalog_reviews = {}
    for side, probe in catalog_requests(task, request, verified, CATALOG_PROMPT).items():
        response, _, attempts = post_with_retry(endpoint, probe["request"])
        catalog_reviews[side] = decode_catalog_grounding(probe, response, attempts)
    reinstated = restore_catalog_proof(verified, catalog_reviews)
    role_reviews = {}
    for side, probe in content_role_requests(task, reinstated, CONTENT_ROLE_PROMPT).items():
        response, _, attempts = post_with_retry(endpoint, probe["request"])
        role_reviews[side] = decode_content_role(probe, response, attempts)
    scoped = filter_content_roles(reinstated, role_reviews)
    reviews = {}
    for side, scope_request in activity_requests(task, request, scoped, ACTIVITY_PROMPT).items():
        response, _, attempts = post_with_retry(endpoint, scope_request["request"])
        reviews[side] = decode_activity(scope_request, response, attempts)
    action_object_reviews = {}
    for side, probe in action_object_requests(task, reviews, ACTION_OBJECT_PROMPT).items():
        response, _, attempts = post_with_retry(endpoint, probe["request"])
        action_object_reviews[side] = decode_action_object(probe, response, attempts)
    row = reviewed_row(task, primary, checks, scoped, reviews, action_object_reviews)
    row["local_content_role_reviews"] = role_reviews
    row["pre_catalog_proof"] = verified
    row["catalog_reviews"] = catalog_reviews
    save(output / "responses" / (task["task_id"] + ".json"), row)
    return row


def replay_decision(task: dict, row: dict) -> dict:
    primary = decode(task, row["response"], row["attempts"])
    task = original_request(task)
    sources = source_tasks(task, primary, SOURCE_PROMPT)
    checks = row["source_checks"]
    assert set(sources) == set(checks)
    for side, probe in sources.items():
        item = checks[side]
        assert item == decode_source(probe, item["response"], item["attempts"]), task["task_id"]
    request = counterpart_task(task, checks, COUNTERPART_PROMPT)
    saved = row["pre_catalog_proof"]
    if request is None:
        assert saved is None
    else:
        assert saved == decode_counterpart(request, saved["response"], saved["attempts"]), task["task_id"]
    catalog_probes = catalog_requests(task, request, saved, CATALOG_PROMPT)
    catalog_reviews = row["catalog_reviews"]
    assert set(catalog_probes) == set(catalog_reviews)
    for side, probe in catalog_probes.items():
        item = catalog_reviews[side]
        assert item == decode_catalog_grounding(probe, item["response"], item["attempts"]), task["task_id"]
    reinstated = restore_catalog_proof(saved, catalog_reviews)
    role_requests = content_role_requests(task, reinstated, CONTENT_ROLE_PROMPT)
    role_reviews = row["local_content_role_reviews"]
    assert set(role_reviews) == set(role_requests)
    for side, probe in role_requests.items():
        item = role_reviews[side]
        assert item == decode_content_role(probe, item["response"], item["attempts"]), task["task_id"]
    scoped = filter_content_roles(reinstated, role_reviews)
    assert scoped == row["unreviewed_proof"], task["task_id"]
    requests = activity_requests(task, request, scoped, ACTIVITY_PROMPT)
    review = row["activity_review"]
    reviews = {} if review is None else review["reviews"]
    assert set(reviews) == set(requests)
    for side, probe in requests.items():
        item = reviews[side]
        assert item == decode_activity(probe, item["response"], item["attempts"]), task["task_id"]
    action_requests = action_object_requests(task, reviews, ACTION_OBJECT_PROMPT)
    action_reviews = row["action_object_reviews"]
    assert set(action_requests) == set(action_reviews)
    for side, probe in action_requests.items():
        item = action_reviews[side]
        assert item == decode_action_object(probe, item["response"], item["attempts"]), task["task_id"]
    rebuilt = reviewed_row(task, primary, checks, scoped, reviews, action_reviews)
    assert row == {
        **rebuilt,
        "pre_catalog_proof": saved,
        "catalog_reviews": catalog_reviews,
        "local_content_role_reviews": role_reviews,
    }, task["task_id"]
    return row
