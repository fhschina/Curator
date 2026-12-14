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

"""Run the selected evidence rubric for both display orders and normalize its verified answer."""

from __future__ import annotations

import hashlib
import logging
from typing import NamedTuple

import data_designer.config as dd

from nemo_curator.stages.text.modifiers import Modify

from .alignment import LineAlignment, profile_for
from .evidence import bound_response_format, summarize_order
from .prepare_evidence import Rubric, render_orders

logger = logging.getLogger(__name__)


def saved_text(value: object) -> str:
    return value if isinstance(value, str) and value.strip() else ""


def prepare_orders(*, rubrics: dict[str, Rubric], excerpt_guide: str, seed_namespace: str, seed_round: int) -> Modify:
    """Prepare both displays once on the CPU, before either model call."""

    if seed_round < 1:
        msg = "seed_round must be positive"
        raise ValueError(msg)

    def prepare(text_a: str, text_b: str, pair_id: str) -> dict:
        a, b = saved_text(text_a), saved_text(text_b)
        alignment = LineAlignment.from_pair(a, b)
        profile = profile_for(alignment)
        pair = {"text_a": a, "text_b": b, "source_profile": profile}
        seed_key = f"{seed_namespace}:{pair_id}:{seed_round}".encode()
        return {
            "seed": int(hashlib.sha256(seed_key).hexdigest()[:8], 16) % 2147483647,
            "source_profile": profile,
            "source_truncated": not (a and b),
            **render_orders(pair, alignment, rubrics[profile], excerpt_guide),
        }

    return Modify(modifier_fn=prepare, input_fields=[["text_a", "text_b", "pair_id"]], output_fields="orders")


class TextMessage(NamedTuple):
    """Supply a text content block to Data Designer's completion message protocol."""

    role: str
    text: str
    replay_data: None = None

    def to_dict(self) -> dict:
        return {"role": self.role, "content": [{"type": "text", "text": self.text}]}


def _order_evidence(orders: dict, order: str, rubric: Rubric) -> dict:
    """Bind the same passage IDs for generation and verification."""
    citations = {span["id"]: span for span in orders[f"citations_{order}"]}
    return {
        "citations": citations,
        "response_format": bound_response_format(rubric.schema, citations, orders),
    }


def judge_column(model_alias: str, order: str, rubrics: dict[str, Rubric]) -> dd.CustomColumnConfig:
    @dd.custom_column_generator(required_columns=["orders"], model_aliases=[model_alias])
    async def complete(row: dict, generator_params: object, models: dict) -> dict:
        del generator_params
        display = row["orders"]
        rubric = rubrics[display["source_profile"]]
        evidence = _order_evidence(display, order, rubric)
        try:
            response = await models[model_alias].acompletion(
                messages=[
                    TextMessage("system", rubric.system),
                    TextMessage("user", display[f"prompt_{order}"]),
                ],
                response_format=evidence["response_format"],
                seed=display["seed"],
            )
        except Exception as exc:
            logger.exception("Model request failed")
            answer = {"error": f"request_failure:{type(exc).__name__}"}
        else:
            if response.choices:
                choice = response.choices[0]
                answer = {"content": choice.message.content, "finish_reason": choice.finish_reason}
            else:
                answer = {"error": "invalid_response_envelope:empty_choices"}
        return {**row, order: answer}

    return dd.CustomColumnConfig(name=order, generator_function=complete)


def _reconcile(a: str, b: str) -> str:
    if "unresolved" in (a, b):
        return "unresolved"
    return a if a == b else "order_inconsistent"


def combine_orders(dataset: str, rubrics: dict[str, Rubric]) -> Modify:
    """Audit both results in the original document coordinates."""

    def audit_order(order: str, row: dict, answer: dict | None, a: str, b: str) -> dict:
        profile = row["source_profile"]
        task = {
            "display_order": order,
            "dataset": dataset,
            "source_profile": profile,
            "source_truncated": row["source_truncated"],
            "seed": row["seed"],
            "text_a": a,
            "text_b": b,
            **_order_evidence(row, order, rubrics[profile]),
        }
        result = summarize_order(task, answer if isinstance(answer, dict) else None)
        judgment = result["judgment"]
        if judgment is None:
            return {**result, "cited_passages": []}
        ids = {witness["span_id"] for side in "ab" for witness in judgment[side]["evidence"]}
        passages = [task["citations"][key] for key in sorted(ids - {"none"})]
        if profile != "separate_prose_passages":
            passages = [{k: v for k, v in span.items() if k != "nearby_counterpart"} for span in passages]
        return {**result, "cited_passages": passages}

    def combine(text_a: str, text_b: str, orders: dict, ab: dict | None, ba: dict | None) -> dict:
        a, b = saved_text(text_a), saved_text(text_b)
        first = audit_order("ab", orders, ab, a, b)
        second = audit_order("ba", orders, ba, b, a)
        decision = {key: _reconcile(first[key], second[key]) for key in ("a_can_replace_b", "b_can_replace_a")}
        return {**decision, "ab": first, "ba": second, "source_truncated": orders["source_truncated"]}

    return Modify(
        modifier_fn=combine,
        input_fields=[["text_a", "text_b", "orders", "ab", "ba"]],
        output_fields="retention_decision",
    )
