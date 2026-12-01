# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: ANN001, ANN202, C901, S101

"""Bind model citations to exact character ranges of the supplied documents."""

import json

from .judge_runtime import audit

_RESPONSE_KEYS = {"reason", "review", "evidence_a", "evidence_b"}


def audit_citations(content, task):
    try:
        reply = json.loads(content)
    except (ValueError, TypeError) as exc:
        return None, ["invalid_json:" + str(exc)], []
    if not isinstance(reply, dict) or set(reply) != _RESPONSE_KEYS:
        return None, ["unexpected_response_fields"], []
    if type(reply["review"]) is not bool:
        return None, ["invalid_review"], []
    additions, errors = {}, []
    for side in "ab":
        witnesses = reply[f"evidence_{side}"]
        additions[f"additional_content_{side}"] = []
        if not isinstance(witnesses, list) or len(witnesses) > 1:
            errors.append(f"invalid_evidence_array:{side}")
            continue
        if not witnesses:
            continue
        (evidence,) = witnesses
        if not isinstance(evidence, dict) or set(evidence) != {"span_id", "contribution"}:
            errors.append(f"invalid_evidence:{side}")
            continue
        span_id = evidence["span_id"]
        span = task["citations"].get(span_id) if isinstance(span_id, str) else None
        if span is None or span_id[0] != side.upper():
            errors.append(f"unknown_or_wrong_side_span:{side}")
            continue
        quote = task[f"text_{side}"][span["start"] : span["end"]]
        assert quote == span["text"]
        additions[f"additional_content_{side}"].append({"quote": quote, "contribution": evidence["contribution"]})
    present = "".join(side for side in "ab" if additions[f"additional_content_{side}"])
    if reply["review"] and present:
        errors.append("review_with_directional_evidence")
    if errors:
        return None, errors, []
    keep = "review" if reply["review"] else {"": "either", "a": "A", "b": "B", "ab": "both"}[present]
    materialized = {"reason": reply["reason"], "keep": keep, **additions, "routine_differences": []}
    return audit(json.dumps(materialized, ensure_ascii=False), task)
