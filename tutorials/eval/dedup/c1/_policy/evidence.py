# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: ANN001, ANN202, C901, PLR0911, PLR0912, PLR2004, RUF001, S101

"""Bind each model span assessment to an exact range of the supplied documents."""

import json
import re
from copy import deepcopy

from .baseline_evidence import audit_citations as audit_baseline_citations
from .catalog_witness import audit_catalog, bind_catalog_format
from .coverage_spans import changed_passages
from .judge_runtime import audit
from .script_coverage import distinct_body_script, script_counts
from .typed_witnesses import audit_witnesses, bind_witness_schema

_SENTENCE_END = re.compile(r"(?<=[.!?。！？])\s+|[。！？]")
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


def bound_response_format(response_format, citations):
    if response_format["json_schema"]["name"] == "c1_catalog_witness":
        return bind_catalog_format(response_format, citations)
    if response_format["json_schema"]["name"] == "c1_typed_witnesses":
        return bind_witness_schema(response_format, citations)
    properties = response_format["json_schema"]["schema"]["properties"]
    if "span_checks" not in properties:
        return response_format
    result = deepcopy(response_format)
    checks = result["json_schema"]["schema"]["properties"]["span_checks"]
    checks["properties"] = dict.fromkeys(citations, _SPAN_SCHEMA)
    checks["required"] = list(citations)
    return result


def _has_label_and_rows(text, start, begin, stop):
    label = text[start:begin].partition("\n")[0].strip()
    row = text[begin:stop].strip()
    return (
        0 < len(label) <= 85
        and label.endswith((":", "："))
        and 0 < len(row) <= 80
        and "\n" not in row
        and not any(mark in row for mark in (":", "：", ".", "!", "?", "。"))
    )


def _display_ranges(text, changed, merge_paragraph_gaps, keep_label_with_rows):
    ranges = []
    for span in changed:
        begin, stop = span["start"], span["end"]
        if ranges:
            prior, previous_end = ranges[-1]
            gap = text[previous_end:begin]
            labelled_rows = keep_label_with_rows and _has_label_and_rows(text, prior, begin, stop)
            if (merge_paragraph_gaps or labelled_rows) and len(gap) <= 3 and not gap.strip():
                begin = ranges.pop()[0]
        ranges.append((begin, stop))
    if not ranges and text.strip():
        start = len(text) - len(text.lstrip())
        ranges = [(start, len(text.rstrip()))]
    for start, end in ranges:
        if end - start <= 700:
            yield start, end
            continue
        boundaries = [start + m.end() for m in _SENTENCE_END.finditer(text[start:end])]
        if not boundaries or boundaries[-1] < end:
            boundaries.append(end)
        begin = start
        for i, stop in enumerate(boundaries):
            if stop - begin >= 350 or i == len(boundaries) - 1:
                yield begin, stop
                begin = stop


def cited_spans(item, merge_paragraph_gaps=True, keep_label_with_rows=False):
    differences = changed_passages(item["text_a"], item["text_b"])
    result = {}
    for side in "ab":
        text = item[f"text_{side}"]
        ranges = _display_ranges(text, differences[f"spans_{side}"], merge_paragraph_gaps, keep_label_with_rows)
        citations = [
            {"id": f"{side.upper()}{index}", "start": begin, "end": end, "text": text[begin:end]}
            for index, (begin, end) in enumerate(ranges, 1)
        ]
        result[f"spans_{side}"] = citations
    return result


def audit_citations(content, task):
    schema = task["request"]["response_format"]["json_schema"]
    if schema["name"] == "c1_catalog_witness":
        return audit_catalog(content, task)
    if schema["name"] == "c1_typed_witnesses":
        return audit_witnesses(content, task)
    if "span_checks" not in schema["schema"]["properties"]:
        return audit_baseline_citations(content, task)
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
        counts = {side: script_counts(task[f"text_{side}"]) for side in "ab"}
        for span_id, span in task["citations"].items():
            side = span_id[0].lower()
            opposite = "b" if side == "a" else "a"
            bucket = additions[f"additional_content_{side}"]
            if checks[span_id]["role"] != "covered" or bucket:
                continue
            script = distinct_body_script(span["text"], counts[opposite])
            if script:
                reason = f"{span_id} preserves a body passage in the {script} script, which is absent in the opposite extract."
                bucket.append({"quote": span["text"], "contribution": reason})
                readings.append(reason)
                script_notes.append(f"body_script_coverage:{span_id}:{script}")
    present = "".join(side for side in "ab" if additions[f"additional_content_{side}"])
    keep = "review" if reply["review"] else {"": "either", "a": "A", "b": "B", "ab": "both"}[present]
    materialized = {"reason": "\n".join(readings), "keep": keep, **additions, "routine_differences": []}
    parsed, audit_errors, notes = audit(json.dumps(materialized, ensure_ascii=False), task)
    return parsed, audit_errors, notes + script_notes
