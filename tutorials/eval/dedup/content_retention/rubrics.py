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

"""Define each rubric's structured response and read it into one common evidence format."""

CATALOG_LIMIT = 280
PROSE_LIMIT = 240
SPAN_ROLES = ("retain", "catalog", "interface", "covered")
ROUTINE = ("catalog_fields", "interface_or_filler", "covered")
SUBSTANTIVE = ("language", "scene_or_experience", "function_or_condition", "explanation_or_record")
WITNESS_TYPES = ("operating_condition", "capability_or_method", "scene_or_record", "explanation", "language")

_TEXT = {"type": "string"}
_REVIEW = {"type": "boolean"}


def _object(fields: dict) -> dict:
    return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}


def _format(name: str, fields: dict) -> dict:
    return {"type": "json_schema", "json_schema": {"name": name, "schema": _object(fields)}}


def _item(citations: dict, side: str, kind: str, span_id: str, claim: str = "") -> dict:
    item = {"kind": kind, "span_id": span_id, "claim": claim}
    if span_id == "none" and kind != "retain":
        return {**item, "quote": None, "start": None, "end": None}
    span = citations.get(span_id)
    if not span or span["side"] != side:
        msg = f"unknown_or_wrong_side_span:{side}"
        raise ValueError(msg)
    return {**item, "quote": span["text"], "start": span["start"], "end": span["end"]}


def _general_format(_citations: dict, _missing_text: bool) -> dict:
    item = _object({"span_id": _TEXT, "contribution": _TEXT})
    evidence = {"type": "array", "maxItems": 1, "items": item}
    return _format(
        "source_evidence", {"reason": _TEXT, "review": _REVIEW, "evidence_a": evidence, "evidence_b": evidence}
    )


def _general(reply: dict, citations: dict, side: str) -> dict:
    if not reply["reason"].strip():
        msg = "missing_reason"
        raise ValueError(msg)
    items = []
    for entry in reply[f"evidence_{side}"]:
        claim = entry["contribution"]
        if not claim.strip():
            msg = f"missing_contribution:{side}"
            raise ValueError(msg)
        items.append(_item(citations, side, "retain", entry["span_id"], claim))
    return {"reading": reply["reason"], "evidence": items}


def _local_format(citations: dict, _missing_text: bool) -> dict:
    check = _object({"uncovered_claim": _TEXT, "role": {**_TEXT, "enum": sorted(SPAN_ROLES)}})
    checks = _object(dict.fromkeys(citations, check))
    return _format("context_checks", {"review": _REVIEW, "overview": _TEXT, "span_checks": checks})


def _local(reply: dict, citations: dict, side: str) -> dict:
    if not reply["overview"].strip():
        msg = "missing_overview"
        raise ValueError(msg)
    items = []
    for span_id, span in citations.items():
        if span["side"] != side:
            continue
        check = reply["span_checks"][span_id]
        claim = check["uncovered_claim"]
        if not claim.strip():
            msg = f"invalid_span_claim_or_role:{span_id}"
            raise ValueError(msg)
        items.append(_item(citations, side, check["role"], span_id, claim))
    return {"reading": reply["overview"], "evidence": items}


def _reading(reply: dict, side: str) -> str:
    reading = reply[f"reading_{side}"]
    if not reading.strip():
        msg = f"invalid_reading:{side}"
        raise ValueError(msg)
    return reading


def _catalog_format(citations: dict, _missing_text: bool) -> dict:
    fields = {"review": _REVIEW}
    for side in "ab":
        ids = [key for key, span in citations.items() if span["side"] == side]
        choices = [*ROUTINE, *(f"{role}:{key}" for role in SUBSTANTIVE for key in ids)]
        fields[f"reading_{side}"] = {**_TEXT, "minLength": 1, "maxLength": CATALOG_LIMIT}
        fields[f"decision_{side}"] = {**_TEXT, "enum": choices}
    return _format("catalog_witness", fields)


def _catalog(reply: dict, citations: dict, side: str) -> dict:
    reading = _reading(reply, side)
    role, _, span_id = reply[f"decision_{side}"].partition(":")
    if reply["review"] and role != "covered":
        msg = "catalog_review_with_directional_role"
        raise ValueError(msg)
    return {"reading": reading, "evidence": [_item(citations, side, role, span_id or "none")]}


def _prose_format(citations: dict, missing_text: bool) -> dict:
    fields = {"review": {**_REVIEW, "enum": [missing_text]}}
    for side in "ab":
        ids = ["none"]
        if not missing_text:
            ids.extend(key for key, span in citations.items() if span["side"] == side)
        fields[f"reading_{side}"] = {**_TEXT, "minLength": 1, "maxLength": PROSE_LIMIT}
        fields[f"witnesses_{side}"] = _object({kind: {**_TEXT, "enum": ids} for kind in WITNESS_TYPES})
    return _format("typed_witnesses", fields)


def _prose(reply: dict, citations: dict, side: str) -> dict:
    items = [_item(citations, side, kind, key) for kind, key in reply[f"witnesses_{side}"].items()]
    return {"reading": _reading(reply, side), "evidence": items}


# The key also names the system template. Use the same schema for generation and validation.
RUBRICS = {
    "general": (_general_format, _general),
    "single_local_edit": (_local_format, _local),
    "catalog_form": (_catalog_format, _catalog),
    "separate_prose_passages": (_prose_format, _prose),
}


def response_format(profile: str, citations: dict, missing_text: bool) -> dict:
    build, _ = RUBRICS[profile]
    return build(citations, missing_text)


def read_judgment(profile: str, reply: dict, citations: dict) -> dict:
    _, read = RUBRICS[profile]
    return {"review": reply["review"], **{side: read(reply, citations, side) for side in "ab"}}
