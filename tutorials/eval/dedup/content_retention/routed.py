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
from data_designer.engine.models.clients.errors import ProviderError
from data_designer.engine.models.utils import ChatMessage
from jinja2 import Environment, FileSystemLoader, StrictUndefined, select_autoescape
from retention import CombineOrders, PrepareOrders, documents_for_pair, saved_text

from nemo_curator.utils.file_utils import get_fs, read_json_file

from .evidence import normalize_answer, summarize_order
from .prepare_evidence import profile_for, render_orders

if TYPE_CHECKING:
    from pathlib import Path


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
    pair = (directory / config["prompt_path"]).read_text(encoding="utf-8")
    path = str(directory / config["response_format_path"])
    formats = read_json_file(path, get_fs(path))
    if formats.get("type") == "json_schema":
        if selected == "auto":
            msg = "Auto mode needs a response format for each rubric."
            raise ValueError(msg)
        formats = {selected: formats}
    names = _PROFILES if selected == "auto" else (selected,)
    return {name: {"system": template.render(rubric=name), "pair": pair, "schema": formats[name]} for name in names}


@dataclass(kw_only=True)
class PrepareRoutedOrders(PrepareOrders):
    """Select the rubric once and prepare both row-specific requests before inference."""

    rubrics: dict = field(repr=False)
    rubric: str
    excerpt_guide: str
    seed_namespace: str
    seed_round: int = 1
    display_columns = ("judge_request", "citation_map", "source_profile")

    def __post_init__(self) -> None:
        if self.pairs_per_batch < 1 or self.seed_round < 1:
            msg = "pairs_per_batch and seed_round must be positive"
            raise ValueError(msg)

    def prepare_pair(self, row: dict, dataset: str) -> tuple[list[dict], bool]:
        documents, incomplete = documents_for_pair(row)
        text_a, text_b = (documents[side][0] for side in "ab")
        profile = profile_for(text_a, text_b) if self.rubric == "auto" else self.rubric
        pair_id = row.get("pair_id")
        if pair_id is None:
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
                "judge_request": json.dumps(item["request"], ensure_ascii=False),
                "citation_map": json.dumps(item["audit"]["citations"], ensure_ascii=False),
                "source_profile": profile,
            }
            for item in prepared
        ]
        return orders, incomplete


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


@dataclass
class CombineRoutedOrders(CombineOrders):
    """Verify the returned evidence and preserve its original source coordinates."""

    audit_columns = ("judge_request", "citation_map", "source_profile")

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
        normalized = (
            normalize_answer(json.loads(answer["content"]), task["source_profile"]) if result["valid"] else None
        )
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
        return {**result, "judgment": normalized, "cited_passages": [task["citations"][key] for key in sorted(ids)]}
