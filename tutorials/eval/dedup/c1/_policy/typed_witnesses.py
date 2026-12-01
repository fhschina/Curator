# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: ANN001, ANN202, C901, PLR0912, PLR2004, S101

"""Bind typed witnesses to exact source spans and derive keep directions."""

import json
from copy import deepcopy

from .judge_runtime import audit

WITNESS_TYPES = (
    "operating_condition",
    "capability_or_method",
    "scene_or_record",
    "explanation",
    "language",
)
SIDES = ("a", "b")


def incomplete(item):
    return any(item[f"document_{side}_completeness"].startswith("truncated") for side in SIDES)


def bind_witness_schema(response_format, citations):
    result = deepcopy(response_format)
    properties = result["json_schema"]["schema"]["properties"]
    for side in SIDES:
        ids = ["none", *(name for name in citations if name[0].lower() == side)]
        member = properties[f"witnesses_{side}"]
        member["properties"] = {kind: {"type": "string", "enum": ids} for kind in WITNESS_TYPES}
        member["required"] = list(WITNESS_TYPES)
    return result


def audit_witnesses(content, task):
    try:
        reply = json.loads(content)
    except (ValueError, TypeError) as exc:
        return None, ["invalid_json:" + str(exc)], []
    expected = {"review", *(f"witnesses_{side}" for side in SIDES), *(f"reading_{side}" for side in SIDES)}
    if not isinstance(reply, dict) or set(reply) != expected:
        return None, ["unexpected_response_fields"], []
    fields = task["request"]["response_format"]["json_schema"]["schema"]["properties"]
    if type(reply["review"]) is not bool or reply["review"] not in fields["review"]["enum"]:
        return None, ["invalid_review"], []
    for side in SIDES:
        reading = reply[f"reading_{side}"]
        if not isinstance(reading, str) or not 0 < len(reading.strip()) <= 240:
            return None, [f"invalid_reading:{side}"], []

    found = {side: {} for side in SIDES}
    errors = []
    for side in SIDES:
        member = reply[f"witnesses_{side}"]
        if not isinstance(member, dict) or set(member) != set(WITNESS_TYPES):
            errors.append(f"incomplete_witness_types:{side}")
            continue
        choices = fields[f"witnesses_{side}"]["properties"]
        for kind in WITNESS_TYPES:
            span_id = member[kind]
            if span_id not in choices[kind]["enum"]:
                errors.append(f"off_scope_witness:{side}:{kind}")
                continue
            if span_id == "none":
                continue
            span = task["citations"].get(span_id) if isinstance(span_id, str) else None
            if span is None or span_id[0].lower() != side:
                errors.append(f"invalid_witness_span:{side}:{kind}")
                continue
            quote = task[f"text_{side}"][span["start"] : span["end"]]
            assert quote == span["text"]
            found[side].setdefault(quote, []).append(f"{kind} ({span_id})")
    if reply["review"] and any(found.values()):
        errors.append("review_with_directional_evidence")
    if errors:
        return None, errors, []
    present = "".join(side for side in SIDES if found[side])
    keep = "review" if reply["review"] else {"": "either", "a": "A", "b": "B", "ab": "both"}[present]
    reason = "\n".join(f"{side.upper()}: {reply[f'reading_{side}']}" for side in SIDES)
    decision = {"keep": keep, "reason": reason, "routine_differences": []}
    for side in SIDES:
        decision[f"additional_content_{side}"] = [
            {"quote": quote, "contribution": ", ".join(kinds)} for quote, kinds in found[side].items()
        ]
    return audit(json.dumps(decision, ensure_ascii=False), task)
