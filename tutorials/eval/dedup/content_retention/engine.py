# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare and audit the first content-retention judgment for each display order."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from jinja2 import Environment, StrictUndefined, Template

from .evidence import audit_citations, bound_response_format, canonical, incomplete
from .prepare_evidence import prepare_evidence, profile_for

ROOT = Path(__file__).resolve().parent
INFERENCE = json.loads((ROOT / "frozen/inference.json").read_text())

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


def summarize_order(task: dict, answer: dict | None) -> dict:
    """Validate the returned evidence and map the displayed sides back to the original pair."""
    parsed, notes, finish = None, [], None
    if answer is None:
        errors = ["request_failure:missing_order"]
    elif "error" in answer:
        errors = [answer["error"]]
    else:
        finish = answer["finish_reason"]
        try:
            parsed, errors, notes = audit_citations(answer["content"], task)
        except (TypeError, KeyError, IndexError) as exc:
            errors = ["invalid_response_envelope:" + str(exc)]
        if finish != "stop":
            errors.append("finish_reason:" + str(finish))

    decision = canonical(parsed["keep"], task["swapped"]) if parsed and not errors else canonical("review")
    return {
        "a_can_replace_b": decision["a_can_replace_b"],
        "b_can_replace_a": decision["b_can_replace_a"],
        "valid": not errors,
        "audit_errors": errors,
        "source_profile": task["source_profile"],
        "seed": task["seed"],
        "request_sha256": task["request_sha256"],
        # JSON gives the writer a stable type across profiles and failed orders.
        "primary_evidence_json": json.dumps(
            {"parsed": parsed, "finish_reason": finish, "audit_notes": notes, "dataset": task["dataset"]},
            ensure_ascii=False,
        ),
    }
