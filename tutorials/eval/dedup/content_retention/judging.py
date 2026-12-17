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

"""Generate one answer per display and reconcile the evidence in the original coordinates."""

from __future__ import annotations

import json
from typing import NamedTuple

import data_designer.config as dd
from data_designer.engine.models.clients import ProviderError, ProviderErrorKind
from jsonschema import Draft202012Validator, ValidationError

from content_retention.policy import protect_distinct_script
from content_retention.rubrics import SUBSTANTIVE, WITNESS_TYPES, read_judgment, response_format


class TextMessage(NamedTuple):
    """Supply a text content block to Data Designer's completion message protocol."""

    role: str
    text: str
    replay_data: None = None

    def to_dict(self) -> dict:
        return {"role": self.role, "content": [{"type": "text", "text": self.text}]}


def _citations(orders: dict, order: str) -> dict:
    return {span["id"]: span for span in orders[f"citations_{order}"]}


def judge_column(model_alias: str, order: str, system: dict) -> dd.CustomColumnConfig:
    @dd.custom_column_generator(required_columns=["orders"], model_aliases=[model_alias])
    async def complete(row: dict, generator_params: object, models: dict) -> dict:
        del generator_params
        orders = row["orders"]
        profile = orders["source_profile"]
        try:
            response = await models[model_alias].acompletion(
                messages=[
                    TextMessage("system", system[profile]),
                    TextMessage("user", orders[f"prompt_{order}"]),
                ],
                response_format=response_format(profile, _citations(orders, order), orders["missing_text"]),
                seed=orders["seed"],
            )
        except ProviderError as exc:
            # An empty preview raises before keep_failed_rows can recover a rejected single-pair batch.
            if exc.kind not in {
                ProviderErrorKind.BAD_REQUEST,
                ProviderErrorKind.CONTEXT_WINDOW_EXCEEDED,
                ProviderErrorKind.UNPROCESSABLE_ENTITY,
            }:
                raise
            return {**row, order: {"error": f"request_failure:{exc.kind.value}"}}
        if not response.choices:
            return {**row, order: {"error": "invalid_response_envelope:empty_choices"}}
        choice = response.choices[0]
        return {**row, order: {"content": choice.message.content, "finish_reason": choice.finish_reason}}

    return dd.CustomColumnConfig(name=order, generator_function=complete)


def _validate_answer(answer: dict, orders: dict, order: str) -> dict:
    if answer.get("error"):
        raise ValueError(answer["error"])
    if answer.get("finish_reason") != "stop":
        msg = f"finish_reason:{answer.get('finish_reason')}"
        raise ValueError(msg)
    try:
        reply = json.loads(answer.get("content"))
    except (TypeError, ValueError) as exc:
        msg = f"invalid_json:{exc}"
        raise ValueError(msg) from exc

    profile = orders["source_profile"]
    citations = _citations(orders, order)
    schema = response_format(profile, citations, orders["missing_text"])["json_schema"]["schema"]
    try:
        Draft202012Validator(schema).validate(reply)
    except ValidationError as exc:
        msg = f"invalid_response_schema:{exc.json_path}:{exc.validator}"
        raise ValueError(msg) from exc
    if orders["missing_text"] and not reply["review"]:
        msg = "decision_with_incomplete_evidence"
        raise ValueError(msg)
    return read_judgment(profile, reply, citations)


def _summarize(order: str, answer: dict | None, orders: dict, text_a: str, text_b: str) -> dict:
    """A can replace B exactly when B contributes no protected evidence."""
    result = {
        "a_can_replace_b": "unresolved",
        "b_can_replace_a": "unresolved",
        "finish_reason": answer.get("finish_reason") if isinstance(answer, dict) else None,
        "audit_notes": [],
        "audit_errors": [],
        "judgment": None,
    }
    if not isinstance(answer, dict):
        result["audit_errors"].append("request_failure:missing_order")
        return result
    try:
        judgment = _validate_answer(answer, orders, order)
    except ValueError as exc:
        result["audit_errors"].append(str(exc))
        return result

    retained = {
        side
        for side in "ab"
        for item in judgment[side]["evidence"]
        if item["span_id"] != "none" and item["kind"] in ("retain", *SUBSTANTIVE, *WITNESS_TYPES)
    }
    if judgment["review"] and retained:
        result["audit_errors"].append("review_with_directional_evidence")
        return result
    result["judgment"] = judgment
    if judgment["review"]:
        return result
    if orders["source_profile"] == "single_local_edit":
        notes = protect_distinct_script(judgment, text_a, text_b)
        retained.update(notes)
        result["audit_notes"] = list(notes.values())
    result["a_can_replace_b"] = "no" if order[1] in retained else "yes"
    result["b_can_replace_a"] = "no" if order[0] in retained else "yes"
    return result


def _reconcile(a: str, b: str) -> str:
    if "unresolved" in (a, b):
        return "unresolved"
    return a if a == b else "order_inconsistent"


def reconcile_orders(text_a: str, text_b: str, orders: dict, ab: dict | None, ba: dict | None) -> dict:
    first = _summarize("ab", ab, orders, text_a, text_b)
    second = _summarize("ba", ba, orders, text_b, text_a)
    return {
        "a_can_replace_b": _reconcile(first["a_can_replace_b"], second["a_can_replace_b"]),
        "b_can_replace_a": _reconcile(first["b_can_replace_a"], second["b_can_replace_a"]),
        "missing_text": orders["missing_text"],
        "source_profile": orders["source_profile"],
        "seed": orders["seed"],
        "ab": first,
        "ba": second,
    }
