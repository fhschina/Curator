# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: ANN001, ANN202, PLR0911, PLR2004, S101

"""Encode a catalog role and its citation in one same-side decision."""

import json
from copy import deepcopy

from .judge_runtime import audit

ROUTINE = ("catalog_fields", "interface_or_filler", "covered")
SUBSTANTIVE = ("language", "scene_or_experience", "function_or_condition", "explanation_or_record")


def bind_catalog_format(response_format, citations):
    result = deepcopy(response_format)
    fields = result["json_schema"]["schema"]["properties"]
    for side in "ab":
        ids = [sid for sid in citations if sid[0].lower() == side]
        fields[f"decision_{side}"]["enum"] = [
            *ROUTINE,
            *(f"{role}:{sid}" for role in SUBSTANTIVE for sid in ids),
        ]
    return result


def audit_catalog(content, task):
    try:
        reply = json.loads(content)
    except (TypeError, ValueError) as error:
        return None, ["catalog_invalid_json:" + str(error)], []
    fields = task["request"]["response_format"]["json_schema"]["schema"]["properties"]
    if not isinstance(reply, dict) or set(reply) != set(fields):
        return None, ["catalog_unexpected_fields"], []
    if type(reply["review"]) is not bool:
        return None, ["catalog_invalid_review"], []
    evidence = {f"additional_content_{side}": [] for side in "ab"}
    for side in "ab":
        decision = reply[f"decision_{side}"]
        reading = reply[f"reading_{side}"]
        if not isinstance(reading, str) or not 0 < len(reading.strip()) <= 280:
            return None, [f"catalog_invalid_reading:{side}"], []
        if not isinstance(decision, str) or decision not in fields[f"decision_{side}"]["enum"]:
            return None, [f"catalog_invalid_decision:{side}"], []
        if reply["review"] and decision != "covered":
            return None, ["catalog_review_with_directional_role"], []
        if decision in ROUTINE:
            continue
        role, sid = decision.split(":")
        span = task["citations"][sid]
        quote = task[f"text_{side}"][span["start"] : span["end"]]
        assert quote == span["text"]
        evidence[f"additional_content_{side}"].append({"quote": quote, "contribution": f"{role}: {reading}"})
    present = "".join(side for side in "ab" if evidence[f"additional_content_{side}"])
    keep = "review" if reply["review"] else {"": "either", "a": "A", "b": "B", "ab": "both"}[present]
    reason = "\n".join(f"{side.upper()}: {reply[f'reading_{side}']}" for side in "ab")
    return audit(
        json.dumps({"keep": keep, "reason": reason, "routine_differences": [], **evidence}, ensure_ascii=False), task
    )
