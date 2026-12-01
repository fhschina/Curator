# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: ANN001, ANN202, S101

"""Verify that newly proposed learning content is actually present on the cited page."""

import json
from copy import deepcopy

from .independent_clauses import _format, _response

LOCAL_ROLES = ("navigation_or_reference_only", "substantive_content_present_here", "unclear")


def content_role_requests(task, proof, system):
    if proof is None or proof["audit_errors"]:
        return {}
    requests = {}
    for side in "ab":
        raw = task[f"text_{side}"]
        witnesses = {
            witness["span_id"][1:]: witness for witness in proof["verified_clauses"] if witness["side"] == side
        }
        if not witnesses:
            continue
        excerpts = {}
        for sid, witness in sorted(witnesses.items(), key=lambda entry: entry[1]["start"]):
            start, end = witness["start"], witness["end"]
            assert raw[start:end] == witness["quote"]
            excerpts[sid] = {"start": start, "end": end, "quote": raw[start:end]}
        request = deepcopy(task["request"])
        request["messages"] = [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": f"Complete focal original:\n<source>\n{raw}\n</source>\n\n"
                "Exact excerpts to classify:\n" + json.dumps(excerpts, ensure_ascii=False, indent=2),
            },
        ]
        request["response_format"] = _format(
            "c1_local_content_role", {sid: {"type": "string", "enum": list(LOCAL_ROLES)} for sid in excerpts}
        )
        requests[side] = {"request": request, "witnesses": witnesses}
    return requests


def decode_content_role(probe, response, attempts):
    reply, errors = _response(response, attempts, "local_content_role")
    decisions = {}
    if not errors:
        if not isinstance(reply, dict) or set(reply) != set(probe["witnesses"]):
            errors.append("local_content_role_unexpected_excerpts")
        else:
            for sid, role in reply.items():
                if role not in LOCAL_ROLES:
                    errors.append(f"local_content_role_invalid_role:{sid}")
                else:
                    decisions[sid] = role
    return {
        "request": probe["request"],
        "response": response,
        "attempts": attempts,
        "audit_errors": errors,
        "decisions": decisions,
    }


def filter_content_roles(proof, reviews):
    if not reviews:
        return proof
    dropped = {
        (side, sid)
        for side, review in reviews.items()
        for sid, role in review["decisions"].items()
        if role == "navigation_or_reference_only"
    }
    return {
        **proof,
        "audit_errors": [
            *proof["audit_errors"],
            *(error for review in reviews.values() for error in review["audit_errors"]),
        ],
        "verified_clauses": [
            witness
            for witness in proof["verified_clauses"]
            if (witness["side"], witness["span_id"][1:]) not in dropped
        ],
    }
