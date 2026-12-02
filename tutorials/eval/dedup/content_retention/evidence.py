# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: ANN001, ANN202, C901, PLR0911, PLR0912, PLR0915, PLR2004, RUF001, S101

"""Bind citations and validate first-pass content-retention decisions."""

import json
import re
from collections import Counter
from copy import deepcopy

import regex

KEEP_DECISIONS = {
    "A": ("SUBSET", "yes", "no"),
    "B": ("SUBSET", "no", "yes"),
    "either": ("DUPLICATE", "yes", "yes"),
    "both": ("DISTINCT", "no", "no"),
    "review": ("UNSURE", "unresolved", "unresolved"),
}

_SPAN_ROLES = {"retain", "catalog", "interface", "covered"}
_RESPONSE_KEYS = {"review", "overview", "span_checks"}
_SPAN_SCHEMA = {
    "type": "object",
    "properties": {
        "uncovered_claim": {"type": "string"},
        "role": {"type": "string", "enum": sorted(_SPAN_ROLES)},
    },
    "required": ["uncovered_claim", "role"],
    "additionalProperties": False,
}

_BASELINE_RESPONSE_KEYS = {"reason", "review", "evidence_a", "evidence_b"}
SCRIPT_LETTERS = regex.compile(
    r"(?P<latin>\p{Latin})|(?P<east_asian>[\p{Han}\p{Hiragana}\p{Katakana}\p{Hangul}])"
    r"|(?P<cyrillic>\p{Cyrillic})|(?P<arabic>\p{Arabic})|(?P<devanagari>\p{Devanagari})"
    r"|(?P<greek>\p{Greek})|(?P<hebrew>\p{Hebrew})|(?P<thai>\p{Thai})",
)
BODY_END = re.compile(r"[。！？]|[.!?؟](?=\s|$)")

ROUTINE = ("catalog_fields", "interface_or_filler", "covered")
SUBSTANTIVE = ("language", "scene_or_experience", "function_or_condition", "explanation_or_record")

WITNESS_TYPES = (
    "operating_condition",
    "capability_or_method",
    "scene_or_record",
    "explanation",
    "language",
)
SIDES = ("a", "b")


def bound_response_format(response_format: dict, citations: dict) -> dict:
    if response_format["json_schema"]["name"] == "c1_catalog_witness":
        return _bind_catalog_format(response_format, citations)
    if response_format["json_schema"]["name"] == "c1_typed_witnesses":
        return _bind_witness_schema(response_format, citations)
    properties = response_format["json_schema"]["schema"]["properties"]
    if "span_checks" not in properties:
        return response_format
    result = deepcopy(response_format)
    checks = result["json_schema"]["schema"]["properties"]["span_checks"]
    checks["properties"] = dict.fromkeys(citations, _SPAN_SCHEMA)
    checks["required"] = list(citations)
    return result


def audit_citations(content: str, task: dict) -> tuple[dict | None, list[str], list[str]]:
    schema = task["request"]["response_format"]["json_schema"]
    if schema["name"] == "c1_catalog_witness":
        return _audit_catalog(content, task)
    if schema["name"] == "c1_typed_witnesses":
        return _audit_witnesses(content, task)
    if "span_checks" not in schema["schema"]["properties"]:
        return _audit_baseline_citations(content, task)
    try:
        reply = json.loads(content)
    except (ValueError, TypeError) as exc:
        return None, ["invalid_json:" + str(exc)], []
    if not isinstance(reply, dict) or set(reply) != _RESPONSE_KEYS:
        return None, ["unexpected_response_fields"], []
    if type(reply["review"]) is not bool:
        return None, ["invalid_review"], []
    if not isinstance(reply["overview"], str) or not reply["overview"].strip():
        return None, ["missing_overview"], []
    checks = reply["span_checks"]
    if not isinstance(checks, dict) or set(checks) != set(task["citations"]):
        return None, ["incomplete_or_unexpected_span_checks"], []
    additions = {f"additional_content_{side}": [] for side in "ab"}
    readings, errors = [reply["overview"]], []
    for span_id, span in task["citations"].items():
        entry = checks[span_id]
        if not isinstance(entry, dict) or set(entry) != {"uncovered_claim", "role"}:
            errors.append(f"invalid_span_check:{span_id}")
            continue
        claim, role = entry["uncovered_claim"], entry["role"]
        if not isinstance(claim, str) or not claim.strip() or not isinstance(role, str) or role not in _SPAN_ROLES:
            errors.append(f"invalid_span_claim_or_role:{span_id}")
            continue
        readings.append(f"{span_id} ({role}): {claim}")
        if role == "retain":
            side = span_id[0].lower()
            quote = task[f"text_{side}"][span["start"] : span["end"]]
            assert quote == span["text"]
            if not additions[f"additional_content_{side}"]:
                additions[f"additional_content_{side}"].append({"quote": quote, "contribution": claim})
    if reply["review"] and any(additions.values()):
        errors.append("review_with_directional_evidence")
    if errors:
        return None, errors, []
    script_notes = []
    if not reply["review"] and schema["name"] == "c1_context_checks":
        counts = {side: _script_counts(task[f"text_{side}"]) for side in "ab"}
        for span_id, span in task["citations"].items():
            side = span_id[0].lower()
            opposite = "b" if side == "a" else "a"
            bucket = additions[f"additional_content_{side}"]
            if checks[span_id]["role"] != "covered" or bucket:
                continue
            script = _distinct_body_script(span["text"], counts[opposite])
            if script:
                reason = f"{span_id} preserves a body passage in the {script} script, which is absent in the opposite extract."
                bucket.append({"quote": span["text"], "contribution": reason})
                readings.append(reason)
                script_notes.append(f"body_script_coverage:{span_id}:{script}")
    present = "".join(side for side in "ab" if additions[f"additional_content_{side}"])
    keep = keep_for_sides(present, review=reply["review"])
    materialized = {"reason": "\n".join(readings), "keep": keep, **additions, "routine_differences": []}
    parsed, audit_errors, notes = audit(json.dumps(materialized, ensure_ascii=False), task)
    return parsed, audit_errors, notes + script_notes


def _audit_baseline_citations(content, task):
    try:
        reply = json.loads(content)
    except (ValueError, TypeError) as exc:
        return None, ["invalid_json:" + str(exc)], []
    if not isinstance(reply, dict) or set(reply) != _BASELINE_RESPONSE_KEYS:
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
    keep = keep_for_sides(present, review=reply["review"])
    materialized = {"reason": reply["reason"], "keep": keep, **additions, "routine_differences": []}
    return audit(json.dumps(materialized, ensure_ascii=False), task)


def _bind_catalog_format(response_format, citations):
    result = deepcopy(response_format)
    fields = result["json_schema"]["schema"]["properties"]
    for side in "ab":
        ids = [sid for sid in citations if sid[0].lower() == side]
        fields[f"decision_{side}"]["enum"] = [
            *ROUTINE,
            *(f"{role}:{sid}" for role in SUBSTANTIVE for sid in ids),
        ]
    return result


def _audit_catalog(content, task):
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
    keep = keep_for_sides(present, review=reply["review"])
    reason = "\n".join(f"{side.upper()}: {reply[f'reading_{side}']}" for side in "ab")
    return audit(
        json.dumps({"keep": keep, "reason": reason, "routine_differences": [], **evidence}, ensure_ascii=False), task
    )


def incomplete(item: dict) -> bool:
    return any(item[f"document_{side}_completeness"].startswith("truncated") for side in SIDES)


def _bind_witness_schema(response_format, citations):
    result = deepcopy(response_format)
    properties = result["json_schema"]["schema"]["properties"]
    for side in SIDES:
        ids = ["none", *(name for name in citations if name[0].lower() == side)]
        member = properties[f"witnesses_{side}"]
        member["properties"] = {kind: {"type": "string", "enum": ids} for kind in WITNESS_TYPES}
        member["required"] = list(WITNESS_TYPES)
    return result


def _audit_witnesses(content, task):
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
    keep = keep_for_sides(present, review=reply["review"])
    reason = "\n".join(f"{side.upper()}: {reply[f'reading_{side}']}" for side in SIDES)
    decision = {"keep": keep, "reason": reason, "routine_differences": []}
    for side in SIDES:
        decision[f"additional_content_{side}"] = [
            {"quote": quote, "contribution": ", ".join(kinds)} for quote, kinds in found[side].items()
        ]
    return audit(json.dumps(decision, ensure_ascii=False), task)


def canonical(keep: object, swapped: bool = False) -> dict[str, str] | None:
    if not isinstance(keep, str) or keep not in KEEP_DECISIONS:
        return None
    if swapped and keep in {"A", "B"}:
        keep = "B" if keep == "A" else "A"
    label, a, b = KEEP_DECISIONS[keep]
    return {"label": label, "a_can_replace_b": a, "b_can_replace_a": b}


def keep_for_sides(present: str, *, review: bool = False) -> str:
    return "review" if review else {"": "either", "a": "A", "b": "B", "ab": "both"}[present]


def audit(content: str, task: dict) -> tuple[dict | None, list[str], list[str]]:
    errors, notes = [], []
    try:
        obj = json.loads(content)
    except (ValueError, TypeError) as exc:
        return None, ["invalid_json:" + str(exc)], notes
    if not isinstance(obj, dict):
        return None, ["output_not_object"], notes
    required = {"additional_content_a", "additional_content_b", "routine_differences", "reason", "keep"}
    errors.extend("missing_field:" + k for k in sorted(required - obj.keys()))
    errors.extend("unexpected_field:" + k for k in sorted(obj.keys() - required))
    keep = obj.get("keep")
    if not isinstance(keep, str) or keep not in KEEP_DECISIONS:
        errors.append("invalid_keep")
    if not isinstance(obj.get("reason"), str) or not obj["reason"].strip():
        errors.append("missing_reason")

    def quote_check(quote, side, location):
        if not isinstance(quote, str) or not quote.strip():
            errors.append("missing_quote:" + location)
        elif quote not in task[f"text_{side}"]:
            if " ".join(quote.split()) in " ".join(task[f"text_{side}"].split()):
                notes.append("whitespace_normalized_quote:" + location)
            else:
                errors.append("unverified_quote:" + location)

    protected = {"a": set(), "b": set()}
    for side in ["a", "b"]:
        additions = obj.get(f"additional_content_{side}")
        if not isinstance(additions, list):
            errors.append("invalid_additional_content:" + side)
            continue
        for i, addition in enumerate(additions):
            location = f"{side}:{i}"
            if not isinstance(addition, dict) or set(addition) != {"quote", "contribution"}:
                errors.append("invalid_contribution_object:" + location)
                continue
            quote_check(addition["quote"], side, location)
            if isinstance(addition["quote"], str):
                protected[side].add(" ".join(addition["quote"].split()))
            if not isinstance(addition["contribution"], str) or not addition["contribution"].strip():
                errors.append("missing_contribution:" + location)
    routine = obj.get("routine_differences")
    if not isinstance(routine, list):
        errors.append("invalid_routine_differences")
    else:
        for i, difference in enumerate(routine):
            if not isinstance(difference, dict) or set(difference) != {"quote_a", "quote_b", "reason"}:
                errors.append(f"invalid_routine_object:{i}")
                continue
            if difference["quote_a"] is None and difference["quote_b"] is None:
                errors.append(f"empty_routine_evidence:{i}")
            if not isinstance(difference["reason"], str) or not difference["reason"].strip():
                errors.append(f"missing_routine_reason:{i}")
            for side in ["a", "b"]:
                quote = difference[f"quote_{side}"]
                if quote is not None:
                    quote_check(quote, side, f"routine:{i}:{side}")
                    if isinstance(quote, str) and " ".join(quote.split()) in protected[side]:
                        errors.append(f"contradictory_evidence:{side}:{i}")
    a, b = obj.get("additional_content_a"), obj.get("additional_content_b")
    if keep == "either" and (a or b):
        errors.append("either_with_protected_additions")
    if keep == "A" and (not a or b):
        errors.append("keep_a_addition_incoherence")
    if keep == "B" and (not b or a):
        errors.append("keep_b_addition_incoherence")
    if (
        any(task.get(f"document_{side}_completeness", "").startswith("truncated") for side in ["a", "b"])
        and keep != "review"
    ):
        errors.append("decision_with_incomplete_evidence")
    return obj, errors, notes


def _script_counts(text):
    return Counter(m.lastgroup for m in SCRIPT_LETTERS.finditer(text) if m[0].isalpha())


def _body_letter_minimum(script):
    return 35 if script == "latin" else 12


def _distinct_body_script(text, opposite_scripts):
    source = text.strip()
    if not source or source.startswith("#") or not BODY_END.search(source):
        return None
    scripts = _script_counts(source)
    if not scripts:
        return None
    script, letters = scripts.most_common(1)[0]
    if (
        letters >= _body_letter_minimum(script)
        and 100 * letters >= 90 * sum(ch.isalpha() for ch in source)
        and not opposite_scripts[script]
        and any(count >= _body_letter_minimum(other) for other, count in opposite_scripts.items())
    ):
        return script
    return None
