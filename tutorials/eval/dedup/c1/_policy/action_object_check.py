# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: ANN001, ANN202

"""Resolve whether a changed-action claim is supported by more than a changed object."""

import json
from copy import deepcopy

from .independent_clauses import _format, _response

SHARED_ACTION_VARIANT = "shared_action_object_variant"
USER_PARAMETER = "shared_action_user_supplied_preference"
TYPES = (SHARED_ACTION_VARIANT, USER_PARAMETER, "separate_action_capability_or_outcome", "unresolved_or_other")


def action_object_requests(task, reviews, system):
    requests = {}
    for side, reply in reviews.items():
        if reply["audit_errors"]:
            continue
        candidates = {
            sid: decision
            for sid, decision in reply["decisions"].items()
            if decision["selected_opposite"] is not None
            and (
                (
                    decision["execution"] == "changed_action_or_applied_use"
                    and decision["terms"] == "ordinary_choice_only"
                )
                or (
                    decision["execution"] == "same_underlying_action"
                    and decision["terms"] == "binding_condition_or_outcome"
                )
            )
        }
        if not candidates:
            continue
        opposite = "b" if side == "a" else "a"
        evidence = {
            sid: {"focal_quote": d["source"]["quote"], "opposite_quote": d["selected_opposite"]["quote"]}
            for sid, d in candidates.items()
        }
        request = deepcopy(task["request"])
        request["messages"] = [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": "Focal and opposite excerpts:\n"
                + json.dumps(evidence, ensure_ascii=False, indent=2)
                + f"\n\nComplete focal original:\n<focal>\n{task[f'text_{side}']}\n</focal>\n"
                + f"\nComplete opposite original:\n<opposite>\n{task[f'text_{opposite}']}\n</opposite>",
            },
        ]
        request["response_format"] = _format(
            "c1_action_or_object", {sid: {"type": "string", "enum": list(TYPES)} for sid in evidence}
        )
        requests[side] = {"request": request, "claims": list(evidence)}
    return requests


def decode_action_object(probe, response, attempts):
    reply, errors = _response(response, attempts, "action_object")
    if not errors and (
        not isinstance(reply, dict)
        or set(reply) != set(probe["claims"])
        or any(choice not in TYPES for choice in reply.values())
    ):
        errors.append("action_object_invalid_choices")
    return {
        "request": probe["request"],
        "response": response,
        "attempts": attempts,
        "choices": reply if not errors else {},
        "audit_errors": errors,
    }
