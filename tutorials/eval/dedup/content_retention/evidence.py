# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Bind citations and validate first-pass content-retention decisions."""

import json
import re
from collections import Counter
from copy import deepcopy

import regex
from jsonschema import Draft202012Validator, ValidationError

KEEP_DECISIONS = {
    "A": ("SUBSET", "yes", "no"),
    "B": ("SUBSET", "no", "yes"),
    "either": ("DUPLICATE", "yes", "yes"),
    "both": ("DISTINCT", "no", "no"),
    "review": ("UNSURE", "unresolved", "unresolved"),
}

_SPAN_ROLES = {"retain", "catalog", "interface", "covered"}
_SPAN_SCHEMA = {
    "type": "object",
    "properties": {
        "uncovered_claim": {"type": "string"},
        "role": {"type": "string", "enum": sorted(_SPAN_ROLES)},
    },
    "required": ["uncovered_claim", "role"],
    "additionalProperties": False,
}

SCRIPT_LETTERS = regex.compile(
    r"(?P<latin>\p{Latin})|(?P<east_asian>[\p{Han}\p{Hiragana}\p{Katakana}\p{Hangul}])"
    r"|(?P<cyrillic>\p{Cyrillic})|(?P<arabic>\p{Arabic})|(?P<devanagari>\p{Devanagari})"
    r"|(?P<greek>\p{Greek})|(?P<hebrew>\p{Hebrew})|(?P<thai>\p{Thai})",
)
BODY_END = re.compile(r"[。\uff01\uff1f]|[.!?؟](?=\s|$)")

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


def bound_response_format(response_format: dict, citations: dict, row: dict) -> dict:
    if row["source_profile"] == "catalog_form":
        return _bind_catalog_format(response_format, citations)
    if row["source_profile"] == "separate_prose_passages":
        return _bind_witness_schema(response_format, citations, row["source_truncated"])
    if row["source_profile"] != "single_local_edit":
        return response_format
    result = deepcopy(response_format)
    checks = result["json_schema"]["schema"]["properties"]["span_checks"]
    checks["properties"] = dict.fromkeys(citations, _SPAN_SCHEMA)
    checks["required"] = list(citations)
    return result


def _bind_catalog_format(response_format: dict, citations: dict) -> dict:
    result = deepcopy(response_format)
    fields = result["json_schema"]["schema"]["properties"]
    for side in "ab":
        ids = [sid for sid in citations if sid[0].lower() == side]
        fields[f"decision_{side}"]["enum"] = [
            *ROUTINE,
            *(f"{role}:{sid}" for role in SUBSTANTIVE for sid in ids),
        ]
    return result


def _bind_witness_schema(response_format: dict, citations: dict, needs_review: bool) -> dict:
    result = deepcopy(response_format)
    properties = result["json_schema"]["schema"]["properties"]
    properties["review"]["enum"] = [needs_review]
    for side in SIDES:
        ids = ["none"] if needs_review else ["none", *(name for name in citations if name[0].lower() == side)]
        member = properties[f"witnesses_{side}"]
        member["properties"] = {kind: {"type": "string", "enum": ids} for kind in WITNESS_TYPES}
        member["required"] = list(WITNESS_TYPES)
    return result


def _script_counts(text: str) -> Counter:
    return Counter(m.lastgroup for m in SCRIPT_LETTERS.finditer(text) if m[0].isalpha())


def _body_letter_minimum(script: str) -> int:
    return 35 if script == "latin" else 12


def _distinct_body_script(text: str, opposite_scripts: Counter) -> str | None:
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


def _quote(task: dict, side: str, span_id: str) -> str:
    span = task["citations"].get(span_id)
    if span is None or not span_id.startswith(side.upper()):
        msg = f"unknown_or_wrong_side_span:{side}"
        raise ValueError(msg)
    quote = task[f"text_{side}"][span["start"] : span["end"]]
    if not quote.strip() or quote != span["text"]:
        msg = f"unverified_quote:{span_id}"
        raise ValueError(msg)
    return quote


def _general_evidence(reply: dict, task: dict, additions: dict) -> str:
    for side in SIDES:
        for item in reply[f"evidence_{side}"]:
            contribution = item["contribution"]
            if not contribution.strip():
                msg = f"missing_contribution:{side}"
                raise ValueError(msg)
            additions[side].append({"quote": _quote(task, side, item["span_id"]), "contribution": contribution})
    return reply["reason"]


def _local_evidence(reply: dict, task: dict, additions: dict) -> list[str]:
    readings = [reply["overview"]]
    if not readings[0].strip():
        msg = "missing_overview"
        raise ValueError(msg)
    for span_id in task["citations"]:
        check = reply["span_checks"][span_id]
        role, claim = check["role"], check["uncovered_claim"]
        if not claim.strip():
            msg = f"invalid_span_claim_or_role:{span_id}"
            raise ValueError(msg)
        readings.append(f"{span_id} ({role}): {claim}")
        side = span_id[0].lower()
        if role == "retain" and not additions[side]:
            additions[side].append({"quote": _quote(task, side, span_id), "contribution": claim})
    return readings


def _protect_distinct_script(reply: dict, task: dict, additions: dict, readings: list[str]) -> list[str]:
    """Retain a covered body passage written in a script absent from the opposite document."""
    if reply["review"]:
        return []
    notes = []
    counts = {side: _script_counts(task[f"text_{side}"]) for side in SIDES}
    for span_id, span in task["citations"].items():
        side = span_id[0].lower()
        if reply["span_checks"][span_id]["role"] != "covered" or additions[side]:
            continue
        opposite = "b" if side == "a" else "a"
        script = _distinct_body_script(span["text"], counts[opposite])
        if script:
            reason = (
                f"{span_id} preserves a body passage in the {script} script, which is absent in the opposite extract."
            )
            additions[side].append({"quote": _quote(task, side, span_id), "contribution": reason})
            readings.append(reason)
            notes.append(f"body_script_coverage:{span_id}:{script}")
    return notes


def _witness_evidence(reply: dict, task: dict, additions: dict) -> str:
    readings = []
    for side in SIDES:
        reading = reply[f"reading_{side}"]
        if not reading.strip():
            msg = f"invalid_reading:{side}"
            raise ValueError(msg)
        readings.append(f"{side.upper()}: {reading}")
        if task["source_profile"] == "catalog_form":
            decision = reply[f"decision_{side}"]
            if reply["review"] and decision != "covered":
                msg = "catalog_review_with_directional_role"
                raise ValueError(msg)
            if decision not in ROUTINE:
                role, span_id = decision.split(":")
                additions[side].append({"quote": _quote(task, side, span_id), "contribution": f"{role}: {reading}"})
        else:
            by_quote = {}
            for kind in WITNESS_TYPES:
                span_id = reply[f"witnesses_{side}"][kind]
                if span_id != "none":
                    quote = _quote(task, side, span_id)
                    by_quote.setdefault(quote, []).append(f"{kind} ({span_id})")
            additions[side].extend(
                {"quote": quote, "contribution": ", ".join(kinds)} for quote, kinds in by_quote.items()
            )
    return "\n".join(readings)


def audit_citations(reply: dict, task: dict) -> tuple[dict | None, list[str], list[str]]:
    """Validate the response shape once, then check ID ownership, source offsets and retention policy."""
    try:
        Draft202012Validator(task["response_format"]["json_schema"]["schema"]).validate(reply)
    except ValidationError as exc:
        return None, [f"invalid_response_schema:{exc.json_path}:{exc.validator}"], []
    additions = {side: [] for side in SIDES}
    notes = []
    try:
        if task["source_profile"] == "general":
            reason = _general_evidence(reply, task, additions)
        elif task["source_profile"] == "single_local_edit":
            readings = _local_evidence(reply, task, additions)
            notes = _protect_distinct_script(reply, task, additions, readings)
            reason = "\n".join(readings)
        else:
            reason = _witness_evidence(reply, task, additions)
    except ValueError as exc:
        return None, [str(exc)], []
    errors = []
    if not reason.strip():
        errors.append("missing_reason")
    present = "".join(side for side in SIDES if additions[side])
    if reply["review"] and present:
        errors.append("review_with_directional_evidence")
    if task["source_truncated"] and not reply["review"]:
        errors.append("decision_with_incomplete_evidence")
    if errors:
        return None, errors, []
    keep = "review" if reply["review"] else {"": "either", "a": "A", "b": "B", "ab": "both"}[present]
    parsed = {
        "keep": keep,
        "reason": reason,
        "routine_differences": [],
        **{f"additional_content_{side}": additions[side] for side in SIDES},
    }
    return parsed, [], notes


def summarize_order(order: dict, answer: dict | None) -> dict:
    """Validate the returned evidence and map the displayed sides back to the original pair."""
    reply, parsed, notes, finish = None, None, [], None
    if answer is None:
        errors = ["request_failure:missing_order"]
    elif answer.get("error"):
        errors = [answer["error"]]
    else:
        finish = answer["finish_reason"]
        try:
            content = answer["content"]
            try:
                reply = json.loads(content)
            except (ValueError, TypeError) as exc:
                errors = ["invalid_json:" + str(exc)]
            else:
                parsed, errors, notes = audit_citations(reply, order)
        except (TypeError, KeyError, IndexError) as exc:
            errors = ["invalid_response_envelope:" + str(exc)]
        if finish != "stop":
            errors.append("finish_reason:" + str(finish))

    keep = parsed["keep"] if parsed and not errors else "review"
    _, a, b = KEEP_DECISIONS[keep]
    if order["display_order"] == "ba":
        a, b = b, a
    return {
        "a_can_replace_b": a,
        "b_can_replace_a": b,
        "valid": not errors,
        "audit_errors": errors,
        "judgment": normalize_answer(reply, order["source_profile"]) if not errors else None,
        "source_profile": order["source_profile"],
        "seed": order["seed"],
        "primary_evidence": {
            "parsed": parsed,
            "finish_reason": finish,
            "audit_notes": notes,
            "dataset": order["dataset"],
        },
    }


def normalize_answer(reply: dict, profile: str) -> dict:
    """Map a validated rubric answer into the same per-side evidence structure."""
    result = {"review": reply["review"]}
    for side in SIDES:
        if profile == "general":
            reading = reply["reason"]
            items = [
                {"kind": "retain", "span_id": item["span_id"], "claim": item["contribution"]}
                for item in reply[f"evidence_{side}"]
            ]
        elif profile == "single_local_edit":
            reading = reply["overview"]
            items = [
                {"kind": check["role"], "span_id": sid, "claim": check["uncovered_claim"]}
                for sid, check in reply["span_checks"].items()
                if sid.startswith(side.upper())
            ]
        elif profile == "catalog_form":
            reading = reply[f"reading_{side}"]
            role, _, sid = reply[f"decision_{side}"].partition(":")
            items = [{"kind": role, "span_id": sid or "none", "claim": ""}]
        else:
            reading = reply[f"reading_{side}"]
            items = [{"kind": kind, "span_id": sid, "claim": ""} for kind, sid in reply[f"witnesses_{side}"].items()]
        result[side] = {"reading": reading, "evidence": items}
    return result
