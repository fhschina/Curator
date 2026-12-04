# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the content-retention policy in the tutorial's main judge step."""

from __future__ import annotations

import json
from pathlib import Path

import data_designer.config as dd
import pandas as pd
from data_designer.engine.models.clients.errors import ProviderError
from data_designer.engine.models.utils import ChatMessage

from nemo_curator.eval.llm_judge.workflow import build_config_builder
from nemo_curator.stages.synthetic.nemo_data_designer import DataDesignerStage
from nemo_curator.tasks import DocumentBatch

from .engine import build_tasks, summarize_order

DEFAULT_JUDGE_CONFIG = Path(__file__).resolve().parents[1] / "judge_config" / "content_retention.yaml"
DECISION_COLUMN = "retention_decision"
DIRECTIONS = ("a_can_replace_b", "b_can_replace_a")
_RESOLVED = {"yes", "no"}


@dd.custom_column_generator(required_columns=["request_json"], model_aliases=["judge"])
async def _infer_order(row: dict, generator_params: object, models: dict) -> dict:  # noqa: ARG001
    """Submit the prepared sampling values, citation-bound schema, and seed for this order."""
    request = json.loads(row["request_json"])
    try:
        response = await models["judge"].acompletion(
            messages=[ChatMessage(**message) for message in request["messages"]],
            temperature=request.get("temperature"),
            top_p=request.get("top_p"),
            response_format=request["response_format"],
            seed=request["seed"],
        )
        choice = response.choices[0]
        answer = {"content": choice.message.content, "finish_reason": choice.finish_reason}
    except ProviderError as exc:
        reason = f"http_{exc.status_code}" if exc.status_code is not None else exc.kind.value
        answer = {"error": "request_failure:" + reason}
    except (IndexError, KeyError, TypeError, ValueError) as exc:
        answer = {"error": "invalid_response_envelope:" + str(exc)}
    row["answer_json"] = json.dumps(answer, ensure_ascii=False)
    return row


def _reconcile(ab: str, ba: str) -> str:
    if ab not in _RESOLVED or ba not in _RESOLVED:
        return "unresolved"
    return ab if ab == ba else "order_inconsistent"


def _combine_orders(ab: dict, ba: dict, *, source_truncated: bool) -> dict:
    return {
        **{direction: _reconcile(ab[direction], ba[direction]) for direction in DIRECTIONS},
        "source_truncated": source_truncated,
        "ab": ab,
        "ba": ba,
    }


class ContentRetentionStage(DataDesignerStage):
    """Run each display order through Data Designer and return one decision per input pair."""

    def __init__(
        self,
        endpoint: str,
        *,
        model_name: str,
        inference_parameters: dict,
        seed_namespace: str,
        judge_config: str | Path = DEFAULT_JUDGE_CONFIG,
    ):
        builder, providers = build_config_builder(
            judge_config,
            endpoint=endpoint.rstrip("/"),
            models=[{"alias": "judge", "model": model_name, "inference_parameters": inference_parameters}],
            judges=[],
        )
        model = builder.model_configs[0]
        parameters = model.inference_parameters
        self.concurrency = parameters.max_parallel_requests
        self.seed_namespace = seed_namespace
        # Hash the same API body Data Designer sends, excluding the client-side timeout.
        body = parameters.generate_kwargs
        body.pop("timeout", None)
        extra_body = body.pop("extra_body", {})
        self.request_defaults = {"model": model.model, **body, **extra_body}
        builder.add_column(dd.CustomColumnConfig(name="answer_json", generator_function=_infer_order))
        super().__init__(config_builder=builder, model_providers=providers)
        self.name = "content_retention"

    def inputs(self) -> tuple[list[str], list[str]]:
        return ["data"], ["pair_id", "text_a", "text_b"]

    def outputs(self) -> tuple[list[str], list[str]]:
        return ["data"], [DECISION_COLUMN]

    def process(self, batch: DocumentBatch) -> DocumentBatch:
        frame = batch.to_pandas()
        decisions = []
        # Bound memory for fully rendered requests, including the long source passages.
        group_size = self.concurrency * 2
        for start in range(0, len(frame), group_size):
            records = frame.iloc[start : start + group_size].to_dict("records")
            pairs = [self._prepare_pair(record) for record in records]
            orders = [
                build_tasks(
                    pair,
                    batch.dataset_name,
                    repeats=1,
                    request_defaults=self.request_defaults,
                    seed_namespace=self.seed_namespace,
                )
                for pair in pairs
            ]
            requests = pd.DataFrame.from_records(
                {
                    "pair_row": pair_row,
                    "task_id": task["task_id"],
                    "request_json": json.dumps(task["request"], ensure_ascii=False),
                }
                for pair_row, pair_orders in enumerate(orders)
                for task in pair_orders
            )
            judged = super().process(DocumentBatch(dataset_name=batch.dataset_name, data=requests)).to_pandas()
            # A failed preview row may be absent. Join back to every submitted order.
            key = ["pair_row", "task_id"]
            answers = judged.set_index(key, verify_integrity=True)["answer_json"].dropna().map(json.loads).to_dict()
            if not answers.keys() <= set(requests.set_index(key).index):
                msg = "Data Designer returned an unknown content-retention order ID."
                raise ValueError(msg)
            for pair_row, (pair, (ab_task, ba_task)) in enumerate(zip(pairs, orders, strict=True)):
                ab = summarize_order(ab_task, answers.get((pair_row, ab_task["task_id"])))
                ba = summarize_order(ba_task, answers.get((pair_row, ba_task["task_id"])))
                truncated = any(pair[f"document_{side}_completeness"].startswith("truncated") for side in "ab")
                decisions.append(_combine_orders(ab, ba, source_truncated=truncated))
        return DocumentBatch(
            dataset_name=batch.dataset_name,
            data=frame.assign(**{DECISION_COLUMN: decisions}),
            _metadata=batch._metadata,
            _stage_perf=batch._stage_perf,
        )

    @staticmethod
    def _prepare_pair(record: dict) -> dict:
        pair = {"review_id": record["pair_id"]}
        for side in "ab":
            text_key = f"text_{side}"
            completeness_key = f"document_{side}_completeness"
            text = record[text_key]
            completeness = record.get(completeness_key)
            pair[text_key] = text if isinstance(text, str) else ""
            if not pair[text_key].strip():
                completeness = "truncated or missing extraction"
            pair[completeness_key] = completeness if isinstance(completeness, str) else "complete saved extraction"
        return pair
