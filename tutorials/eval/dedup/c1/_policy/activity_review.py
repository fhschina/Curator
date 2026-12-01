# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: ANN001, ANN202, PLR0913

"""Audit claimed new activities using the original operation in each source."""

import json
from copy import deepcopy

from .action_object_check import SHARED_ACTION_VARIANT, USER_PARAMETER
from .independent_clauses import _format, _object, _response, final_row

ORDINARY_VARIANT = "same_activity_ordinary_variant"
EXECUTIONS = ("same_underlying_action", "changed_action_or_applied_use", "unknown_or_other")
TERMS = ("ordinary_choice_only", "binding_condition_or_outcome", "unknown_or_other")


def activity_requests(task, counterpart, proof, system):
    if proof is None or proof["audit_errors"]:
        return {}
    candidates = {
        (w["side"], w["span_id"]): w
        for w in proof["verified_clauses"]
        if w["coverage"] == "uncovered_effect_or_function"
    }
    groups = {}
    for key, finding in counterpart["propositions"].items():
        side, span_id = finding["side"], finding["span_id"]
        if (side, span_id) not in candidates:
            continue
        groups.setdefault(side, {})[span_id[1:]] = {
            "source": {field: finding[field] for field in ("side", "span_id", "start", "end", "quote")},
            "opposite_anchors": counterpart["opposite_excerpts"][key],
        }
    requests = {}
    for side, unsorted_claims in groups.items():
        opposite = "b" if side == "a" else "a"
        claims = dict(sorted(unsorted_claims.items(), key=lambda item: item[1]["source"]["start"]))
        fields = {
            key: _object(
                {
                    "anchor": {"type": "string", "enum": ["none", *item["opposite_anchors"]]},
                    "execution": {"type": "string", "enum": list(EXECUTIONS)},
                    "terms": {"type": "string", "enum": list(TERMS)},
                }
            )
            for key, item in claims.items()
        }
        visible = {
            key: {
                "focal_quote": {k: v for k, v in item["source"].items() if k in {"start", "end", "quote"}},
                "opposite_anchors": item["opposite_anchors"],
            }
            for key, item in claims.items()
        }
        request = deepcopy(task["request"])
        request["messages"] = [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": f"Complete focal original:\n<focal>\n{task[f'text_{side}']}\n</focal>\n\n"
                f"Complete opposite original:\n<opposite>\n{task[f'text_{opposite}']}\n</opposite>\n\n"
                "Exact focal claims and nearby opposite excerpts:\n"
                + json.dumps(visible, ensure_ascii=False, indent=2),
            },
        ]
        request["response_format"] = _format("c1_focal_activity_execution_and_terms", fields)
        requests[side] = {**task, "request": request, "activity_claims": claims}
    return requests


def decode_activity(probe, response, attempts):
    reply, errors = _response(response, attempts, "activity_review")
    decisions = {}
    if not errors:
        if not isinstance(reply, dict) or set(reply) != set(probe["activity_claims"]):
            errors.append("activity_unexpected_claims")
        else:
            for key, entry in reply.items():
                candidates = probe["activity_claims"][key]["opposite_anchors"]
                if (
                    not isinstance(entry, dict)
                    or set(entry) != {"anchor", "execution", "terms"}
                    or entry["execution"] not in EXECUTIONS
                    or entry["terms"] not in TERMS
                    or not isinstance(entry["anchor"], str)
                    or entry["anchor"] not in {"none", *candidates}
                ):
                    errors.append(f"activity_invalid_relation:{key}")
                    continue
                if entry["execution"] == "same_underlying_action" and entry["terms"] == "ordinary_choice_only":
                    relation = ORDINARY_VARIANT
                elif entry["terms"] == "binding_condition_or_outcome":
                    relation = "changed_binding_condition_or_outcome"
                elif entry["execution"] == "changed_action_or_applied_use":
                    relation = "different_action_or_capability"
                else:
                    relation = "unresolved_or_other_contribution"
                decisions[key] = {
                    **entry,
                    "relation": relation,
                    "source": probe["activity_claims"][key]["source"],
                    "selected_opposite": candidates.get(entry["anchor"]),
                }
    return {
        "request": probe["request"],
        "response": response,
        "attempts": attempts,
        "audit_errors": errors,
        "decisions": decisions,
    }


def reviewed_row(task, primary, checks, proof, reviews, action_object_reviews):
    review = (
        None
        if not reviews
        else {
            "reviews": reviews,
            "decisions": {
                f"{side}:{name}": decision
                for side, reply in reviews.items()
                for name, decision in reply["decisions"].items()
            },
            "audit_errors": [error for reply in reviews.values() for error in reply["audit_errors"]],
        }
    )
    if review is not None:
        for side, check in action_object_reviews.items():
            review["audit_errors"].extend(check["audit_errors"])
            for sid, choice in check["choices"].items():
                key = f"{side}:{sid}"
                decision = review["decisions"][key]
                ordinary = choice == USER_PARAMETER or (
                    choice == SHARED_ACTION_VARIANT and decision["terms"] == "ordinary_choice_only"
                )
                if ordinary:
                    review["decisions"][key] = {
                        **decision,
                        "relation": ORDINARY_VARIANT,
                        "confirmed_object_variant": choice,
                    }
    audited = proof
    if review is not None:
        support = {}
        for decision in review["decisions"].values():
            key = (decision["source"]["side"], decision["source"]["span_id"])
            is_ordinary = decision["relation"] == ORDINARY_VARIANT and decision["selected_opposite"] is not None
            support.setdefault(key, []).append(is_ordinary)
        suppressed = {key for key, findings in support.items() if all(findings)}
        audited = {
            **proof,
            "audit_errors": [*proof["audit_errors"], *review["audit_errors"]],
            "verified_clauses": [
                witness
                for witness in proof["verified_clauses"]
                if witness["coverage"] != "uncovered_effect_or_function"
                or (witness["side"], witness["span_id"]) not in suppressed
            ],
        }
    row = final_row(task, primary, checks, audited)
    row["unreviewed_proof"] = proof
    row["activity_review"] = review
    row["action_object_reviews"] = action_object_reviews
    return row
