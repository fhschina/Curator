# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the content-retention policy in the tutorial's main judge step."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from itertools import islice

from nemo_curator.stages.base import ProcessingStage
from nemo_curator.tasks import DocumentBatch

from .engine import INFERENCE, build_tasks, evaluate

DECISION_COLUMN = "retention_decision"
DIRECTIONS = ("a_can_replace_b", "b_can_replace_a")
_RESOLVED = {"yes", "no"}


def _summarize_order(row: dict) -> dict:
    return {
        **{direction: row["effective_canonical"][direction] for direction in DIRECTIONS},
        "valid": row["valid"],
        "audit_errors": row["audit_errors"],
        "source_profile": row["source_profile"],
        "seed": row["seed"],
        "request_sha256": row["request_sha256"],
        # Use one stable writer type even when an order has no parsed evidence.
        "primary_evidence_json": json.dumps(
            {
                "parsed": row["parsed"],
                "finish_reason": row["finish_reason"],
                "audit_notes": row["audit_notes"],
                "dataset": row["dataset"],
            },
            ensure_ascii=False,
        ),
    }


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


@dataclass
class ContentRetentionStage(ProcessingStage[DocumentBatch, DocumentBatch]):
    """Evaluate both text orders and keep one decision per original pair."""

    endpoint: str
    concurrency: int = INFERENCE["concurrency"]
    name: str = "content_retention"

    def inputs(self) -> tuple[list[str], list[str]]:
        return ["data"], ["pair_id", "text_a", "text_b"]

    def outputs(self) -> tuple[list[str], list[str]]:
        return ["data"], [DECISION_COLUMN]

    def process(self, batch: DocumentBatch) -> DocumentBatch:
        frame = batch.to_pandas()
        records = frame.to_dict("records")
        evaluate_order = partial(evaluate, endpoint=f"{self.endpoint.rstrip('/')}/chat/completions")
        decisions = []
        # Limit how many fully rendered prompts are held in memory at a time.
        with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
            pending = iter(records)
            while group := list(islice(pending, self.concurrency * 2)):
                inputs = [self._prepare_pair(record) for record in group]
                tasks = (task for item in inputs for task in build_tasks(item, batch.dataset_name, repeats=1))
                results = pool.map(evaluate_order, tasks)
                orders = zip(results, results, strict=True)
                for item, (ab, ba) in zip(inputs, orders, strict=True):
                    truncated = any(item[f"document_{side}_completeness"].startswith("truncated") for side in "ab")
                    decisions.append(
                        _combine_orders(_summarize_order(ab), _summarize_order(ba), source_truncated=truncated)
                    )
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
