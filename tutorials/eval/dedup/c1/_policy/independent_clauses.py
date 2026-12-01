# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: ANN001, ANN202, PLR2004, S101

"""Extract propositions in one source context before comparing full counterparts."""

import json
from copy import deepcopy

from .counterpart_excerpts import _letter_grams, _search_index
from .judge_runtime import canonical
from .operative_proof import EFFECT_LIMIT, allowed_source_sides, apply_proof
from .source_statements import statement_spans

SOURCE_SLOTS = {
    "commitment": ("schedule_or_eligibility", "commitment_or_restriction"),
    "activity_or_function": ("specified_function", "procedure_or_worked_example", "distinct_service"),
    "content": ("narrative_or_record", "substantive_explanation"),
}
PROTECTING_OUTCOMES = (
    "uncovered_effect_or_function",
    "uncovered_event_fact_or_worked_instance",
    "distinct_body_language",
)
OUTCOMES = (
    *PROTECTING_OUTCOMES,
    "covered_same_knowledge",
    "routine_catalog_value",
    "routine_shared_service_option",
    "routine_interface_publisher_or_pointer",
    "no_supported_assertion",
)
REASON_LIMIT = 180
COMMON_LIMIT = 280


def _object(fields):
    return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}


def _format(name, fields):
    return {"type": "json_schema", "json_schema": {"name": name, "schema": _object(fields)}}


def _short_text(limit):
    return {"type": "string", "minLength": 1, "maxLength": limit}


def _bounded(value, limit):
    return isinstance(value, str) and 0 < len(value.strip()) <= limit


def _response(response, attempts, stage):
    status = attempts[-1].get("http_status")
    if status != 200:
        return None, [f"{stage}_request_failure:{status or 'network_error'}"]
    try:
        choice = response["choices"][0]
        if choice["finish_reason"] != "stop":
            return None, [f"{stage}_finish_reason:{choice['finish_reason']}"]
        return json.loads(choice["message"]["content"]), []
    except (KeyError, IndexError, TypeError, ValueError) as error:
        return None, [f"{stage}_invalid_envelope:{error}"]


def source_tasks(task, primary, system):
    probes = {}
    for side in allowed_source_sides(task, primary):
        raw = task[f"text_{side}"]
        citations = {sid[1:]: {**span, "display_id": sid} for sid, span in statement_spans(task, side).items()}
        other = "b" if side == "a" else "a"
        opposite = " ".join(task[f"text_{other}"].split())
        different_words, shared_words = [], []
        for sid, span in citations.items():
            quote = span["text"]
            assert raw[span["start"] : span["end"]] == quote
            displayed = (
                f'<span id="{sid}" parent="P{span["parent"][1:]}" start="{span["start"]}" end="{span["end"]}">\n'
                f"{quote}\n</span>"
            )
            matches = " ".join(quote.split()) in opposite
            (shared_words if matches else different_words).append(displayed)
        excerpts = (
            "Statements whose wording is not found verbatim in the other extract:\n"
            + "\n".join(different_words)
            + "\n\nStatements with a verbatim wording match in the other extract:\n"
            + "\n".join(shared_words)
        )
        user = (
            f"Source completeness: {task[f'document_{side}_completeness']}\n"
            f"Original excerpts with character positions:\n{excerpts}\n\n"
            f"Complete original source:\n<source>\n{raw}\n</source>"
        )
        slots = {}
        for slot, kinds in SOURCE_SLOTS.items():
            fields = {
                "span_id": {"type": "string", "enum": list(citations)},
                "kind": {"type": "string", "enum": list(kinds)},
                "effect": _short_text(EFFECT_LIMIT),
            }
            slots[slot] = {"type": "array", "maxItems": 1, "items": _object(fields)}
        request = {
            **task["request"],
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "response_format": _format("c1_three_source_proposition_types", slots),
        }
        probes[side] = {**task, "request": request, "source_side": side, "source_citations": citations}
    return probes


def decode_source(probe, response, attempts):
    side = probe["source_side"]
    reply, errors = _response(response, attempts, "source")
    findings = []
    if not errors:
        if not isinstance(reply, dict) or set(reply) != set(SOURCE_SLOTS):
            errors.append(f"source_unexpected_fields:{side}")
        else:
            for slot, kinds in SOURCE_SLOTS.items():
                values = reply[slot]
                if not isinstance(values, list) or len(values) > 1:
                    errors.append(f"source_invalid_slot:{side}:{slot}")
                    continue
                for entry in values:
                    if not isinstance(entry, dict) or set(entry) != {"span_id", "kind", "effect"}:
                        errors.append(f"source_invalid_entry:{side}:{slot}")
                        continue
                    sid, kind, effect = (entry[k] for k in ("span_id", "kind", "effect"))
                    if (
                        not isinstance(sid, str)
                        or sid not in probe["source_citations"]
                        or kind not in kinds
                        or not _bounded(effect, EFFECT_LIMIT)
                    ):
                        errors.append(f"source_invalid_evidence:{side}:{slot}")
                        continue
                    span = probe["source_citations"][sid]
                    start, end = span["start"], span["end"]
                    quote = probe[f"text_{side}"][start:end]
                    assert quote == span["text"]
                    findings.append(
                        {
                            "side": side,
                            "span_id": span["display_id"],
                            "kind": kind,
                            "start": start,
                            "end": end,
                            "quote": quote,
                            "effect": effect,
                            "parent_span_id": span["parent"],
                        }
                    )
    return {
        "request": probe["request"],
        "response": response,
        "attempts": attempts,
        "audit_errors": errors,
        "findings": findings,
    }


def _counterpart_candidates(task, findings):
    indexes = {side: _search_index(task[f"text_{side}"]) for side in "ab"}
    linked = {}
    for key, finding in findings.items():
        other = "b" if finding["side"] == "a" else "a"
        text = task[f"text_{other}"]
        grams = _letter_grams(finding["quote"])
        ranked = sorted(
            indexes[other], key=lambda entry: 2 * len(grams & entry[2]) / (len(grams) + len(entry[2])), reverse=True
        )
        linked[key] = {
            f"C{i}": {"start": start, "end": end, "quote": text[start:end]}
            for i, (start, end, _) in enumerate(ranked[:4], 1)
        }
    return linked


def counterpart_task(task, checks, system):
    if any(record["audit_errors"] for record in checks.values()):
        return None
    findings = {
        f"{side.upper()}_{i}": finding
        for side, record in checks.items()
        for i, finding in enumerate(record["findings"], 1)
    }
    if not findings:
        return None
    linked = _counterpart_candidates(task, findings)
    request = deepcopy(task["request"])
    request["messages"][0]["content"] = system
    request["messages"][1]["content"] += (
        "\n\nSource propositions to verify against both complete originals:\n"
        + json.dumps(
            {
                key: {
                    "source": {k: v for k, v in finding.items() if k != "kind"},
                    "nearby_opposite_excerpts": linked[key],
                }
                for key, finding in findings.items()
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    assessment = {
        "source_learning": _short_text(REASON_LIMIT),
        "opposite_learning": _short_text(REASON_LIMIT),
        "outcome": {"type": "string", "enum": list(OUTCOMES)},
    }
    fields = {
        key: _object(
            {
                "counterpart_anchor": {"type": "string", "enum": ["none_or_elsewhere", *linked[key]]},
                **assessment,
            }
        )
        for key in findings
    }
    request["response_format"] = _format(
        "c1_common_operation_and_coverage",
        {
            "common_operation": _short_text(COMMON_LIMIT),
            "assessments": _object(fields),
        },
    )
    return {**task, "request": request, "propositions": findings, "opposite_excerpts": linked}


def decode_counterpart(probe, response, attempts):
    reply, errors = _response(response, attempts, "counterpart")
    verified, selected_anchors = [], {}
    if not errors:
        if (
            not isinstance(reply, dict)
            or set(reply) != {"common_operation", "assessments"}
            or not _bounded(reply["common_operation"], COMMON_LIMIT)
            or not isinstance(reply["assessments"], dict)
            or set(reply["assessments"]) != set(probe["propositions"])
        ):
            errors.append("counterpart_unexpected_keys")
        else:
            for key, item in reply["assessments"].items():
                expected = {"counterpart_anchor", "source_learning", "opposite_learning", "outcome"}
                options = probe["opposite_excerpts"][key]
                if (
                    not isinstance(item, dict)
                    or set(item) != expected
                    or item["counterpart_anchor"] not in {"none_or_elsewhere", *options}
                    or item["outcome"] not in OUTCOMES
                    or not _bounded(item["source_learning"], REASON_LIMIT)
                    or not _bounded(item["opposite_learning"], REASON_LIMIT)
                ):
                    errors.append(f"counterpart_invalid_assessment:{key}")
                    continue
                selected_anchors[key] = options.get(item["counterpart_anchor"])
                if item["outcome"] in PROTECTING_OUTCOMES:
                    verified.append(
                        {
                            **probe["propositions"][key],
                            "coverage": item["outcome"],
                            "effect": item["source_learning"],
                            "counterpart": item["opposite_learning"],
                        }
                    )
    return {
        "request": probe["request"],
        "response": response,
        "attempts": attempts,
        "audit_errors": errors,
        "verified_clauses": verified,
        "counterpart_anchors": selected_anchors,
        "common_operation": reply["common_operation"] if not errors else None,
    }


def final_row(task, primary, checks, verified):
    row = apply_proof(task, primary, verified)
    row["source_checks"] = checks
    errors = [error for record in checks.values() for error in record["audit_errors"]]
    if errors:
        assert verified is None
        row["audit_errors"] = [*row["audit_errors"], *errors]
        row["canonical"] = None
        row["effective_canonical"] = canonical("review")
        row["valid"] = False
    return row
