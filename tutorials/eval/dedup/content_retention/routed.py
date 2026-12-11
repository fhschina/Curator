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
import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import data_designer.config as dd
import pandas as pd
from data_designer.engine.models.clients.errors import ProviderError
from data_designer.engine.models.utils import ChatMessage
from jinja2 import Environment, FileSystemLoader, StrictUndefined, select_autoescape
from jsonschema import Draft202012Validator

from nemo_curator.stages.base import ProcessingStage
from nemo_curator.stages.synthetic.nemo_data_designer import DataDesignerStage
from nemo_curator.tasks import DocumentBatch
from nemo_curator.utils.file_utils import get_fs, read_json_file

from .evidence import summarize_order
from .prepare_evidence import profile_for, render_orders

if TYPE_CHECKING:
    from pathlib import Path


_SOURCE = "source__"
_PROFILES = ("general", "single_local_edit", "catalog_form", "separate_prose_passages")


def load_rubrics(config: dict, directory: Path) -> dict:
    selected = config["rubric"]
    if selected != "auto" and selected not in _PROFILES:
        msg = f"Unknown retention rubric: {selected!r}"
        raise ValueError(msg)
    system = directory / config["system_prompt_path"]
    env = Environment(
        loader=FileSystemLoader(system.parent),
        undefined=StrictUndefined,
        autoescape=select_autoescape(enabled_extensions=(), default_for_string=False),
    )
    template = env.get_template(system.name)
    pair_path = directory / config["prompt_path"]
    pair = pair_path.read_text(encoding="utf-8")
    env.compile(pair, name=pair_path.name, filename=str(pair_path))
    path = str(directory / config["response_format_path"])
    formats = read_json_file(path, get_fs(path))
    if formats.get("type") == "json_schema":
        if selected == "auto":
            msg = "Auto mode needs a response format for each rubric."
            raise ValueError(msg)
        formats = {selected: formats}
    names = _PROFILES if selected == "auto" else (selected,)
    rubrics = {}
    for name in names:
        try:
            response_format = formats[name]
            schema = response_format["json_schema"]["schema"]
        except (KeyError, TypeError) as exc:
            msg = f"Missing response schema for rubric {name!r} in {path}"
            raise ValueError(msg) from exc
        Draft202012Validator.check_schema(schema)
        rubrics[name] = {"system": template.render(rubric=name), "pair": pair, "schema": response_format}
    return rubrics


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


def document_batch(source: DocumentBatch, records: list[dict], columns: list[str] | None = None) -> DocumentBatch:
    return DocumentBatch(
        dataset_name=source.dataset_name,
        data=pd.DataFrame.from_records(records, columns=columns),
        _metadata=source._metadata.copy(),
        _stage_perf=list(source._stage_perf),
    )


@dataclass(kw_only=True)
class PrepareRoutedOrders(ProcessingStage[DocumentBatch, DocumentBatch]):
    """Select the rubric once and prepare both row-specific requests before inference."""

    rubrics: dict = field(repr=False)
    rubric: str
    excerpt_guide: str
    seed_namespace: str
    seed_round: int = 1
    pairs_per_batch: int = 12
    name = "prepare_retention_orders"

    def __post_init__(self) -> None:
        if self.pairs_per_batch < 1 or self.seed_round < 1:
            msg = "pairs_per_batch and seed_round must be positive"
            raise ValueError(msg)

    def inputs(self) -> tuple[list[str], list[str]]:
        return ["data"], ["text_a", "text_b"]

    def outputs(self) -> tuple[list[str], list[str]]:
        return ["data"], [
            "order_row_id",
            "source_truncated",
            "source__text_a",
            "source__text_b",
            "judge_request",
            "citation_map",
            "source_profile",
        ]

    def prepare_pair(self, row: dict, dataset: str) -> tuple[list[dict], bool]:
        documents, incomplete = documents_for_pair(row)
        text_a, text_b = (documents[side][0] for side in "ab")
        profile = profile_for(text_a, text_b) if self.rubric == "auto" else self.rubric
        pair_id = row.get("pair_id")
        if pd.api.types.is_scalar(pair_id) and pd.isna(pair_id):
            pair_id = hashlib.sha256(json.dumps([text_a, text_b], ensure_ascii=False).encode()).hexdigest()
        displays = [
            {
                "pair_id": pair_id,
                "source_profile": profile,
                "display_order": order,
                "source_truncated": incomplete,
                "dataset": dataset,
                "text_a": documents[order[0]][0],
                "text_b": documents[order[1]][0],
                "document_a_completeness": documents[order[0]][1],
                "document_b_completeness": documents[order[1]][1],
            }
            for order in ("ab", "ba")
        ]
        prepared = render_orders(
            displays, self.rubrics[profile], self.excerpt_guide, self.seed_namespace, self.seed_round
        )
        # JSON prevents tabular backends from merging different row-specific schema keys.
        orders = [
            {
                "judge_request": json.dumps(request, ensure_ascii=False),
                "citation_map": json.dumps(citations, ensure_ascii=False),
                "source_profile": profile,
            }
            for request, citations in prepared
        ]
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


def judge_column(name: str, model_alias: str) -> dd.CustomColumnConfig:
    @dd.custom_column_generator(required_columns=["judge_request"], model_aliases=[model_alias])
    async def complete(row: dict, generator_params: object, models: dict) -> dict:
        del generator_params
        request = json.loads(row["judge_request"])
        try:
            response = await models[model_alias].acompletion(
                messages=[ChatMessage(**message) for message in request["messages"]],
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
        return {**row, name: answer}

    return dd.CustomColumnConfig(name=name, generator_function=complete)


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


def _reconcile(a: str, b: str) -> str:
    if "unresolved" in (a, b):
        return "unresolved"
    return a if a == b else "order_inconsistent"


@dataclass
class CombineRoutedOrders(ProcessingStage[DocumentBatch, DocumentBatch]):
    """Verify the returned evidence and preserve its original source coordinates."""

    judgment_column: str = "judgment"
    name = "combine_retention_orders"

    def inputs(self) -> tuple[list[str], list[str]]:
        return ["data"], [
            "order_row_id",
            "source_truncated",
            "source__text_a",
            "source__text_b",
            self.judgment_column,
            "judge_request",
            "citation_map",
            "source_profile",
        ]

    def outputs(self) -> tuple[list[str], list[str]]:
        return ["data"], ["text_a", "text_b", "retention_decision"]

    def audit_order(self, row: dict, source: dict, order: str, dataset: str) -> dict:
        request = json.loads(row["judge_request"])
        task = {
            "display_order": order,
            "dataset": dataset,
            "source_profile": row["source_profile"],
            "source_truncated": row["source_truncated"],
            "response_format": request["response_format"],
            "seed": request["seed"],
            "citations": json.loads(row["citation_map"]),
        }
        for side, original in zip("ab", order, strict=True):
            task[f"text_{side}"] = saved_text(source[f"text_{original}"])
        answer = row.get(self.judgment_column)
        result = summarize_order(task, answer if isinstance(answer, dict) else None)
        normalized = result["judgment"]
        ids = (
            {
                witness["span_id"]
                for side in "ab"
                for witness in normalized[side]["evidence"]
                if witness["span_id"] != "none"
            }
            if normalized is not None
            else set()
        )
        return {**result, "cited_passages": [task["citations"][key] for key in sorted(ids)]}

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
