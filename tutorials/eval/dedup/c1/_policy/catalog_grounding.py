# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: ANN001, ANN202, S101

"""Verify the actual subject of operational evidence dismissed as a catalog field."""

import json
from copy import deepcopy

from .independent_clauses import _format, _object, _response

REVIEW_KINDS = {"distinct_service", "procedure_or_worked_example", "specified_function"}
SOURCE_ROLES = (
    "catalog_identity_or_ordinary_variant",
    "explicit_action_procedure_or_capability",
    "ordinary_interface_or_pointer",
    "unsupported_or_unclear",
)
COVERAGE = ("same_substantive_content", "absent_or_materially_different", "not_established")


def catalog_requests(task, counterpart, proof, system):
    if proof is None or proof["audit_errors"]:
        return {}
    assessments = json.loads(proof["response"]["choices"][0]["message"]["content"])["assessments"]
    grouped = {}
    for name, claim in counterpart["propositions"].items():
        if assessments[name]["outcome"] != "routine_catalog_value" or claim["kind"] not in REVIEW_KINDS:
            continue
        side = claim["side"]
        grouped.setdefault(side, {})[claim["span_id"][1:]] = claim
    requests = {}
    for side, unsorted_claims in grouped.items():
        opposite = "b" if side == "a" else "a"
        claims = dict(sorted(unsorted_claims.items(), key=lambda item: item[1]["start"]))
        visible = {}
        for sid, claim in claims.items():
            parent = task["citations"][claim["parent_span_id"]]
            text = task[f"text_{side}"]
            assert text[claim["start"] : claim["end"]] == claim["quote"]
            assert text[parent["start"] : parent["end"]] == parent["text"]
            visible[sid] = {
                "focal_quote": claim["quote"],
                "start": claim["start"],
                "end": claim["end"],
                "parent_context": parent["text"],
            }
        request = deepcopy(task["request"])
        request["messages"] = [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": "Exact focal excerpts and their original context:\n"
                + json.dumps(visible, ensure_ascii=False, indent=2)
                + f"\n\nComplete focal original:\n<focal>\n{task[f'text_{side}']}\n</focal>\n"
                + f"\nComplete opposite original:\n<opposite>\n{task[f'text_{opposite}']}\n</opposite>",
            },
        ]
        request["response_format"] = _format(
            "c1_catalog_context_and_coverage",
            {
                sid: _object(
                    {
                        "source_role": {"type": "string", "enum": list(SOURCE_ROLES)},
                        "opposite_coverage": {"type": "string", "enum": list(COVERAGE)},
                    }
                )
                for sid in claims
            },
        )
        requests[side] = {"request": request, "claims": claims}
    return requests


def decode_catalog_grounding(probe, response, attempts):
    reply, errors = _response(response, attempts, "catalog_grounding")
    decisions = {}
    restored = []
    if not errors:
        if not isinstance(reply, dict) or set(reply) != set(probe["claims"]):
            errors.append("catalog_grounding_unexpected_claims")
        else:
            for sid, item in reply.items():
                if (
                    not isinstance(item, dict)
                    or set(item) != {"source_role", "opposite_coverage"}
                    or item["source_role"] not in SOURCE_ROLES
                    or item["opposite_coverage"] not in COVERAGE
                ):
                    errors.append(f"catalog_grounding_invalid_assessment:{sid}")
                    continue
                claim = probe["claims"][sid]
                decisions[sid] = {**item, "source": claim}
                if (
                    item["source_role"] == "explicit_action_procedure_or_capability"
                    and item["opposite_coverage"] == "absent_or_materially_different"
                ):
                    restored.append({**claim, "coverage": "uncovered_effect_or_function"})
    return {
        "request": probe["request"],
        "response": response,
        "attempts": attempts,
        "audit_errors": errors,
        "decisions": decisions,
        "restored_clauses": restored,
    }


def restore_catalog_proof(proof, reviews):
    if not reviews:
        return proof
    seen = {(w["side"], w["span_id"]) for w in proof["verified_clauses"]}
    accepted = list(proof["verified_clauses"])
    errors = list(proof["audit_errors"])
    for item in reviews.values():
        errors.extend(item["audit_errors"])
        for witness in item["restored_clauses"]:
            key = (witness["side"], witness["span_id"])
            if key not in seen:
                seen.add(key)
                accepted.append(witness)
    return {**proof, "audit_errors": errors, "verified_clauses": accepted}
