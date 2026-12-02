# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: S101

"""Run and validate the first content-retention judgment for each display order."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from functools import lru_cache
from http import HTTPStatus
from pathlib import Path

import requests
from jinja2 import Environment, StrictUndefined, Template

from .evidence import audit_citations, bound_response_format, canonical, incomplete
from .prepare_evidence import prepare_evidence, profile_for

ROOT = Path(__file__).resolve().parent
INFERENCE = json.loads((ROOT / "frozen/inference.json").read_text())
REQUEST_KEYS = ("task_id", "review_id", "dataset", "repeat", "swapped", "seed", "request_sha256")

_PROFILE_DIRS = {
    "general": ROOT / "profiles/general",
    "single_local_edit": ROOT / "profiles/local",
    "catalog_form": ROOT / "profiles/catalog",
    "separate_prose_passages": ROOT,
}
_COMPACT_EXCERPT_GUIDE = """
Cross-check these short original excerpts against their retrieved opposite
passages and both full documents. Retrieval uses surface wording. A nearby
quote can show a contrast, and a missing quote does not establish a loss.
Read the original heading and identify the operation or rule the value
actually controls. Compare the relevant subject, constraint and outcome.

A part's package dimensions are ordinary catalog fields; an explicit
size requirement on a port can change which equipment connects. For the
same offered service, an optional message, occasion category or date
chosen by the customer is an ordinary choice. An actual opening window,
effective cutoff or binding prerequisite changes when or how the service
is available. Infer no restriction from a title or generic form control.
Use the original parent span ID if citing an excerpt. Continue evaluating
the full originals separately for independent substantive prose.
"""


@dataclass(frozen=True)
class Profile:
    system: str
    pair: Template
    response_format: dict


@lru_cache(maxsize=len(_PROFILE_DIRS))
def _load_profile(name: str) -> Profile:
    frozen = _PROFILE_DIRS[name] / "frozen"
    pair_path = ROOT / "frozen" / ("pair.jinja" if name == "separate_prose_passages" else "shared_pair.jinja")
    # These templates render plain-text prompts and retain the literal source.
    env = Environment(undefined=StrictUndefined, autoescape=False)  # noqa: S701
    return Profile(
        env.from_string((frozen / "system.jinja").read_text()).render(),
        env.from_string(pair_path.read_text()),
        json.loads((frozen / "response_format.json").read_text()),
    )


def sha(value: str | bytes) -> str:
    return hashlib.sha256(value.encode() if isinstance(value, str) else value).hexdigest()


def orient(item: dict, swapped: bool) -> dict:
    result = dict(item)
    if swapped:
        for a, b in [("text_a", "text_b"), ("document_a_completeness", "document_b_completeness")]:
            result[a], result[b] = result[b], result[a]
    return result


def build_tasks(item: dict, dataset: str, repeats: int) -> list[dict]:
    """Render both display orders while tying each pair of orders to the same seed."""
    rid = item["review_id"]
    profile = profile_for(item["text_a"], item["text_b"])
    config = _load_profile(profile)
    tasks = []
    for swapped in (False, True):
        pair = orient(item, swapped)
        context, citations, excerpts = prepare_evidence(pair, profile)
        prompt = config.pair.render(**pair, **context)
        if any(excerpts.values()):
            prompt += "\n\n" + _COMPACT_EXCERPT_GUIDE + json.dumps(excerpts, ensure_ascii=False, indent=2)
        response_format = bound_response_format(config.response_format, citations)
        if profile == "separate_prose_passages":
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
            tasks.append(task)
    return tasks


def decode(task: dict, body: dict | None, attempts: list[dict]) -> dict:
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


def post_with_retry(
    endpoint: str, payload: dict, timeout: tuple[float, float] = (10, 600), retry_delay: float = 1
) -> tuple[dict | None, str | None, list[dict]]:
    attempts, body, failure = [], None, None
    for attempt in range(2):
        failure = None
        try:
            response = requests.post(endpoint, json=payload, timeout=timeout)
            try:
                body = response.json()
            except ValueError:
                body = {"raw_text": response.text}
            attempts.append(
                {
                    "http_status": response.status_code,
                    "elapsed_seconds": response.elapsed.total_seconds(),
                    "response": body,
                }
            )
            if response.status_code >= HTTPStatus.INTERNAL_SERVER_ERROR and attempt == 0:
                time.sleep(retry_delay)
                continue
            if response.status_code != HTTPStatus.OK:
                failure = f"http_{response.status_code}"
            break
        except requests.RequestException as exc:
            failure = str(exc)
            attempts.append({"network_error": failure})
            if attempt == 0:
                time.sleep(retry_delay)
    return body, failure, attempts


def evaluate(task: dict, endpoint: str) -> dict:
    response, _, attempts = post_with_retry(endpoint, task["request"])
    return {**decode(task, response, attempts), "source_profile": task["source_profile"]}
