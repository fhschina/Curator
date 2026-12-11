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

import json
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

import pandas as pd

from nemo_curator.stages.base import ProcessingStage
from nemo_curator.stages.synthetic.nemo_data_designer import DataDesignerStage
from nemo_curator.tasks import DocumentBatch

if TYPE_CHECKING:
    from collections.abc import Iterator


_SEPARATORS = re.compile(r"(?<=[.!?。\uff01\uff1f])\s+|[。\uff01\uff1f]")
_CITATION = re.compile(r"\b[AB][0-9]+\b")
_PROTECTED = {"fact_or_passage", "condition_or_method", "language"}
_MAX_GAP = 3
_MAX_PASSAGE = 700
_MIN_CHUNK = 350
_SOURCE = "source__"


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


def saved_text(value: object) -> str:
    return value if isinstance(value, str) and value.strip() else ""


def documents_for_pair(row: dict) -> tuple[dict[str, tuple[str, str]], bool]:
    """Resolve extraction status once for the prompt, schema, and audit of both display orders."""
    documents = {}
    incomplete = False
    for side in "ab":
        text = saved_text(row[f"text_{side}"])
        raw_status = row.get(f"document_{side}_completeness")
        status = raw_status.strip().casefold() if isinstance(raw_status, str) else ""
        if not text:
            status = "truncated or missing extraction"
            incomplete = True
        elif status.startswith("truncated") or status in {"incomplete", "missing"}:
            incomplete = True
        elif status in {"complete", "complete saved extraction"}:
            status = "complete saved extraction"
        else:
            status = "completeness not recorded"
        documents[side] = (text, status)
    return documents, incomplete


@dataclass
class PrepareOrders(ProcessingStage[DocumentBatch, DocumentBatch]):
    """Expand each source occurrence into two identifiable judge rows with source columns."""

    pairs_per_batch: int = 12
    name = "prepare_retention_orders"
    display_columns = ("text_a", "text_b", "completeness_a", "completeness_b", "citation_text", "audit_passages")

    def inputs(self) -> tuple[list[str], list[str]]:
        return ["data"], ["text_a", "text_b"]

    def outputs(self) -> tuple[list[str], list[str]]:
        return ["data"], [
            "order_row_id",
            "source_truncated",
            "source__text_a",
            "source__text_b",
            *self.display_columns,
        ]

    def prepare_pair(self, row: dict, _dataset: str) -> tuple[list[dict], bool]:
        by_side, incomplete = documents_for_pair(row)
        documents = [by_side["a"], by_side["b"]]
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
                    "audit_passages": json.dumps(passages, ensure_ascii=False),
                }
            )
        return orders, incomplete

    def process(self, batch: DocumentBatch) -> list[DocumentBatch]:
        source = batch.to_pandas()
        result = []
        for start in range(0, len(source), self.pairs_per_batch):
            orders = []
            for index, row in enumerate(source.iloc[start : start + self.pairs_per_batch].to_dict("records"), start):
                displays, truncated = self.prepare_pair(row, batch.dataset_name)
                source_fields = {_SOURCE + key: value for key, value in row.items()}
                for order, display in zip(("ab", "ba"), displays, strict=True):
                    orders.append(
                        {
                            **source_fields,
                            **display,
                            "order_row_id": f"{batch.task_id}:{index:020d}:{order}",
                            "source_truncated": truncated,
                        }
                    )
            result.append(document_batch(batch, orders))
        return result


def document_batch(source: DocumentBatch, records: list[dict], columns: list[str] | None = None) -> DocumentBatch:
    return DocumentBatch(
        dataset_name=source.dataset_name,
        data=pd.DataFrame.from_records(records, columns=columns),
        _metadata=source._metadata.copy(),
        _stage_perf=list(source._stage_perf),
    )


class PairJudgeStage(DataDesignerStage):
    """Join generated columns to their input display IDs when inference omits a row."""

    def inputs(self) -> tuple[list[str], list[str]]:
        dependencies = {key for column in self.config_builder.get_column_configs() for key in column.required_columns}
        _, generated = self.outputs()
        return ["data"], ["order_row_id", *sorted(dependencies.difference(generated, {"order_row_id"}))]

    def outputs(self) -> tuple[list[str], list[str]]:
        generated = [
            key for col in self.config_builder.get_column_configs() for key in (col.name, *col.side_effect_columns)
        ]
        return ["data"], generated

    @classmethod
    def for_stage(cls, stage: ProcessingStage) -> ProcessingStage:
        if not isinstance(stage, DataDesignerStage):
            return stage
        return cls(config_builder=stage.config_builder, model_providers=stage.model_providers).with_(
            name=stage.name, runtime_env=stage.runtime_env, num_workers=stage.num_workers()
        )

    def process(self, batch: DocumentBatch) -> DocumentBatch:
        result = super().process(batch)
        source = batch.to_pandas().set_index("order_row_id", verify_integrity=True)
        generated = result.to_pandas()
        if generated.empty:
            _, generated_columns = self.outputs()
            missing = {key: None for key in generated_columns if key not in source}
            result.data = source.assign(**missing).reset_index()
            return result
        generated = generated.set_index("order_row_id", verify_integrity=True)
        if not generated.index.isin(source.index).all():
            msg = "Judge returned display IDs outside its input batch"
            raise ValueError(msg)
        if len(generated) < len(source):
            additions = generated.columns.difference(source.columns, sort=False)
            result.data = source.join(generated[additions], how="left").reset_index()
        return result


def _audit(answer: dict | None, passages: list[list[str]], order: str, incomplete: bool) -> dict:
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
            elif score in ("covered", "routine", "review"):
                decisions[original] = "unresolved" if score == "review" else "yes"
            else:
                errors.append(f"unknown_score:{side}")
    if incomplete and any(value != "unresolved" for value in decisions.values()):
        errors.append("decision_with_incomplete_evidence")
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
    audit_columns = ("audit_passages",)

    def inputs(self) -> tuple[list[str], list[str]]:
        return ["data"], [
            "order_row_id",
            "source_truncated",
            "source__text_a",
            "source__text_b",
            self.judgment_column,
            *self.audit_columns,
        ]

    def outputs(self) -> tuple[list[str], list[str]]:
        return ["data"], ["text_a", "text_b", "retention_decision"]

    def audit_order(self, row: dict, _source: dict, order: str, _dataset: str) -> dict:
        return _audit(row.get(self.judgment_column), json.loads(row["audit_passages"]), order, row["source_truncated"])

    def process(self, batch: DocumentBatch) -> DocumentBatch:
        frame = batch.to_pandas().set_index("order_row_id", verify_integrity=True)
        rows = frame.to_dict("index")
        records = []
        for pair_key in sorted({key.rsplit(":", 1)[0] for key in rows}):
            orders = {order: rows.pop(f"{pair_key}:{order}", None) for order in ("ab", "ba")}
            surviving = orders["ab"] if orders["ab"] is not None else orders["ba"]
            if surviving is None:
                msg = f"Unexpected display-order ID for {pair_key!r}"
                raise ValueError(msg)
            source = {k.removeprefix(_SOURCE): v for k, v in surviving.items() if k.startswith(_SOURCE)}
            judgments = {}
            for order, row in orders.items():
                # A filtered order shares the pair context but has no answer to audit.
                audit_row = row if row is not None else {**surviving, self.judgment_column: None}
                judgments[order] = self.audit_order(audit_row, source, order, batch.dataset_name)
            decision = {
                key: _reconcile(judgments["ab"][key], judgments["ba"][key])
                for key in ("a_can_replace_b", "b_can_replace_a")
            }
            records.append(
                {
                    **source,
                    "retention_decision": {**decision, **judgments, "source_truncated": surviving["source_truncated"]},
                }
            )
        if rows:
            msg = f"Unexpected display-order row IDs: {list(rows)[:2]}"
            raise ValueError(msg)
        source_columns = [col.removeprefix(_SOURCE) for col in frame if col.startswith(_SOURCE)]
        columns = list(dict.fromkeys([*source_columns, "retention_decision"]))
        return document_batch(batch, records, columns)
