# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: ANN001, ANN202

"""Bind verified differences to a source and its replacement direction."""

import json
from copy import deepcopy

from .judge_runtime import audit, canonical

SUFFIX = {
    "A": ("b",),
    "B": ("a",),
    "either": ("a", "b"),
    "both": (),
    "review": (),
}
PROOF_PROFILES = {"general", "separate_prose_passages", "single_local_edit"}
EFFECT_LIMIT = 160
KINDS = (
    "schedule_or_eligibility",
    "commitment_or_restriction",
    "specified_function",
    "procedure_or_worked_example",
    "distinct_service",
)


def allowed_source_sides(task, primary):
    if task["source_profile"] not in PROOF_PROFILES or not primary["valid"]:
        return ()
    return tuple(
        side for side in SUFFIX[primary["parsed"]["keep"]] if any(sid[0].lower() == side for sid in task["citations"])
    )


def apply_proof(task, primary, checked):
    row = {**primary, "proof": checked, "primary": primary, "source_profile": task["source_profile"]}
    if checked is None:
        return row
    if checked["audit_errors"]:
        row["audit_errors"] = [*primary["audit_errors"], *checked["audit_errors"]]
        row["canonical"] = None
        row["effective_canonical"] = canonical("review")
        row["valid"] = False
        return row
    result = deepcopy(primary["parsed"])
    for witness in checked["verified_clauses"]:
        result[f"additional_content_{witness['side']}"].append(
            {
                "quote": witness["quote"],
                "contribution": witness["effect"],
            }
        )
    keep = "".join(side for side in "ab" if result[f"additional_content_{side}"])
    result["keep"] = {"": "either", "a": "A", "b": "B", "ab": "both"}[keep]
    parsed, errors, notes = audit(json.dumps(result, ensure_ascii=False), task)
    decision = canonical(result["keep"], task["swapped"]) if not errors else None
    return {
        **row,
        "parsed": parsed,
        "audit_errors": errors,
        "audit_notes": [*row["audit_notes"], *notes],
        "canonical": decision,
        "effective_canonical": decision or canonical("review"),
        "valid": not errors,
    }
