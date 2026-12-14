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

"""Render the two display orders with the selected rubric and bound citations."""

import json
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

from jinja2 import Environment, FileSystemLoader, StrictUndefined, Template, select_autoescape
from jsonschema import Draft202012Validator

from .alignment import LineAlignment, aligned_groups, cited_spans
from .excerpts import add_counterparts, search_index, short_changes


class Rubric(NamedTuple):
    system: str
    pair: str
    schema: dict


def load_rubrics(directory: Path) -> dict[str, Rubric]:
    env = Environment(loader=FileSystemLoader(directory), undefined=StrictUndefined, autoescape=select_autoescape())
    pair = (directory / "pair.jinja").read_text(encoding="utf-8")
    formats = json.loads((directory / "response_formats.json").read_text(encoding="utf-8"))
    rubrics = {}
    for name, schema in formats.items():
        Draft202012Validator.check_schema(schema["json_schema"]["schema"])
        rubrics[name] = Rubric(env.get_template(f"{name}.jinja").render(), pair, schema)
    return rubrics


@lru_cache(maxsize=1)
def _template(source: str) -> Template:
    return Environment(undefined=StrictUndefined, autoescape=select_autoescape(default_for_string=False)).from_string(
        source
    )


_LABEL_WITH_ROWS = {"single_local_edit", "separate_prose_passages"}


def render_orders(ab: dict, alignment: LineAlignment, rubric: Rubric, excerpt_guide: str) -> dict:
    """Build the model inputs and traceable passages for the two display rows."""
    profile = ab["source_profile"]
    context = cited_spans(ab, profile in _LABEL_WITH_ROWS)
    indexes = {side: search_index(ab[f"text_{side}"]) for side in "ab"}
    if profile == "separate_prose_passages":
        context["change_groups"] = add_counterparts(ab, aligned_groups(alignment, **context), indexes)
    excerpts = {
        side: short_changes(ab[f"text_{side}"], context[f"spans_{side}"], ab[f"text_{other}"], indexes[other])
        for side, other in ("ab", "ba")
    }
    reverse_context = {}
    reverse_excerpts = {}
    for side, other in ("ab", "ba"):
        reverse_context[f"spans_{side}"] = [
            {**span, "id": side.upper() + span["id"][1:]} for span in context[f"spans_{other}"]
        ]
        reverse_excerpts[side] = [
            {**excerpt, "parent": side.upper() + excerpt["parent"][1:]} for excerpt in excerpts[other]
        ]
    if profile == "separate_prose_passages":
        reverse_context["change_groups"] = aligned_groups(alignment.reversed(), **reverse_context)

    template = _template(rubric.pair)
    prepared = {}
    for order, spans, quotes in (("ab", context, excerpts), ("ba", reverse_context, reverse_excerpts)):
        first, second = order
        prompt = template.render(
            source_profile=profile, text_a=ab[f"text_{first}"], text_b=ab[f"text_{second}"], **spans
        )
        if any(quotes.values()):
            prompt += "\n\n" + excerpt_guide + json.dumps(quotes, ensure_ascii=False, indent=2)
        prepared[f"prompt_{order}"] = prompt
        prepared[f"citations_{order}"] = [
            {"nearby_counterpart": None, **span} for side in "ab" for span in spans[f"spans_{side}"]
        ]
    return prepared
