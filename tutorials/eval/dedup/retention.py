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

"""Prepare both display orders for the native judge and reconcile their cited decisions."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import pandas as pd

from nemo_curator.stages.base import ProcessingStage
from nemo_curator.tasks import DocumentBatch

if TYPE_CHECKING:
    from collections.abc import Iterator


_SEPARATORS = re.compile(r"(?<=[.!?。\uff01\uff1f])\s+|[。\uff01\uff1f]")
_CITATION = re.compile(r"\b[AB][0-9]+\b")
_PROTECTED = {"fact_or_passage", "condition_or_method", "language"}
_MAX_GAP = 3
_MAX_PASSAGE = 700
_MIN_CHUNK = 350
_SOURCE = "retention_source_pairs"


def _passages(text: str, other: str) -> list[str]:
    """Label differing lines, joining short whitespace gaps and splitting long passages at sentences."""
    shared_lines = set(other.splitlines(keepends=True))
    ranges = []
    end = 0
    for line in text.splitlines(keepends=True):
        start, end = end, end + len(line)
        if not line.strip() or line in shared_lines:
            continue
        if ranges:
            gap = text[ranges[-1][1] : start]
            if len(gap) <= _MAX_GAP and not gap.strip():
                start, _ = ranges.pop()
        ranges.append((start, end))
    if not ranges and text.strip():
        ranges.append((len(text) - len(text.lstrip()), len(text.rstrip())))

    return [piece for start, end in ranges for piece in _split_passage(text[start:end])]


def _split_passage(excerpt: str) -> Iterator[str]:
    if len(excerpt) <= _MAX_PASSAGE:
        yield excerpt
        return
    offset = 0
    for boundary in _SEPARATORS.finditer(excerpt):
        if boundary.end() - offset >= _MIN_CHUNK:
            yield excerpt[offset : boundary.end()]
            offset = boundary.end()
    if offset < len(excerpt):
        yield excerpt[offset:]


def _document(row: dict, side: str) -> tuple[str, str]:
    text = row[f"text_{side}"]
    if not isinstance(text, str) or not text.strip():
        return "", "truncated or missing extraction"
    status = row.get(f"document_{side}_completeness")
    return text, status if isinstance(status, str) else "complete saved extraction"


@dataclass
class PrepareOrders(ProcessingStage[DocumentBatch, DocumentBatch]):
    """Keep the source occurrences with the batch so a missing judge row can be reported."""

    pairs_per_batch: int = 12
    name = "prepare_retention_orders"

    def inputs(self) -> tuple[list[str], list[str]]:
        return ["data"], ["text_a", "text_b"]

    def outputs(self) -> tuple[list[str], list[str]]:
        return ["data"], ["order_row_id", "text_a", "text_b", "completeness_a", "completeness_b", "citation_text"]

    def prepare_pair(self, row: dict, _dataset: str) -> tuple[list[dict], list, bool]:
        documents = [_document(row, side) for side in "ab"]
        passages = [_passages(documents[i][0], documents[1 - i][0]) for i in range(2)]
        orders = []
        for a, b in ((0, 1), (1, 0)):
            citations = [
                f"[{side}{n}] {quote}"
                for side, index in (("A", a), ("B", b))
                for n, quote in enumerate(passages[index], start=1)
            ]
            orders.append(
                {
                    "text_a": documents[a][0],
                    "text_b": documents[b][0],
                    "completeness_a": documents[a][1],
                    "completeness_b": documents[b][1],
                    "citation_text": "\n".join(citations) or "(no changed passages)",
                }
            )
        return orders, passages, any(status.startswith("truncated") for _, status in documents)

    def process(self, batch: DocumentBatch) -> list[DocumentBatch]:
        source = batch.to_pandas()
        result = []
        for start in range(0, len(source), self.pairs_per_batch):
            sources = []
            orders = []
            for row in source.iloc[start : start + self.pairs_per_batch].to_dict("records"):
                displays, audit, truncated = self.prepare_pair(row, batch.dataset_name)
                sources.append((row, audit, truncated))
                for display in displays:
                    orders.append({**display, "order_row_id": len(orders)})
            result.append(replace(batch, data=pd.DataFrame(orders), _metadata={**batch._metadata, _SOURCE: sources}))
        return result


def _audit(answer: dict | None, passages: list[list[str]], order: str) -> dict:
    citations = {
        f"{shown}{n}": quote
        for shown, original in zip("AB", order, strict=True)
        for n, quote in enumerate(passages["ab".index(original)], start=1)
    }
    errors = []
    decisions = {}
    cited_ids = set()
    if not isinstance(answer, dict):
        errors.append("missing_judgment")
    else:
        for side, original in zip("ab", order, strict=True):
            field = answer.get(f"added_content_{side}")
            if not isinstance(field, dict):
                errors.append(f"missing_score:{side}")
                continue
            score, reason = field.get("score"), field.get("reasoning")
            if not isinstance(reason, str) or not reason.strip():
                errors.append(f"missing_explanation:{side}")
                continue
            ids = set(_CITATION.findall(reason))
            cited_ids.update(ids)
            if ids - citations.keys():
                errors.append(f"unknown_citation:{side}")
            if isinstance(score, str) and score in _PROTECTED:
                if not any(i.startswith(side.upper()) for i in ids & citations.keys()):
                    errors.append(f"missing_own_citation:{side}")
                decisions[original] = "no"
            elif score in ("covered", "routine"):
                decisions[original] = "yes"
            elif score == "review":
                decisions[original] = "unresolved"
            else:
                errors.append(f"unknown_score:{side}")
    return {
        "a_can_replace_b": "unresolved" if errors else decisions["b"],
        "b_can_replace_a": "unresolved" if errors else decisions["a"],
        "valid": not errors,
        "audit_errors": errors,
        "judgment": answer if isinstance(answer, dict) else None,
        "cited_passages": [{"id": key, "text": citations[key]} for key in sorted(cited_ids & citations.keys())],
    }


def _reconcile(a: str, b: str) -> str:
    if "unresolved" in (a, b):
        return "unresolved"
    return a if a == b else "order_inconsistent"


@dataclass
class CombineOrders(ProcessingStage[DocumentBatch, DocumentBatch]):
    """Restore both decisions to source order, including source pairs with no valid response."""

    judgment_column: str = "judgment"
    name = "combine_retention_orders"

    def inputs(self) -> tuple[list[str], list[str]]:
        return ["data"], ["order_row_id"]

    def outputs(self) -> tuple[list[str], list[str]]:
        return ["data"], ["retention_decision"]

    def audit_order(self, answer: dict | None, context: list, order: str) -> dict:
        return _audit(answer, context, order)

    def process(self, batch: DocumentBatch) -> DocumentBatch:
        metadata = batch._metadata.copy()
        sources = metadata.pop(_SOURCE)
        judged = batch.to_pandas()
        answers = (
            {}
            if judged.empty
            else judged.set_index("order_row_id", verify_integrity=True)[self.judgment_column].to_dict()
        )
        if answers.keys() - set(range(2 * len(sources))):
            msg = "Judge returned an unexpected display-order row ID."
            raise ValueError(msg)
        records = []
        for i, (row, context, truncated) in enumerate(sources):
            ab = self.audit_order(answers.get(2 * i), context, "ab")
            ba = self.audit_order(answers.get(2 * i + 1), context, "ba")
            decision = {key: _reconcile(ab[key], ba[key]) for key in ("a_can_replace_b", "b_can_replace_a")}
            records.append(
                {**row, "retention_decision": {**decision, "ab": ab, "ba": ba, "source_truncated": truncated}}
            )
        return replace(batch, data=pd.DataFrame(records), _metadata=metadata)
