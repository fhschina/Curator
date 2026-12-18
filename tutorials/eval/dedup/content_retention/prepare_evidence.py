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

"""Prepare the AB and BA prompts with the same source passages and seed."""

import hashlib
import json
from functools import lru_cache
from pathlib import Path

from jinja2 import DictLoader, Environment, FileSystemLoader, StrictUndefined, Template, select_autoescape

from content_retention.alignment import MAX_ANCHOR_CHARS, align_lines, aligned_groups, cited_spans, reverse_operations
from content_retention.excerpts import add_counterparts, search_index, short_changes
from content_retention.profiles import profile_for
from content_retention.rubrics import (
    CATALOG_LIMIT,
    PROSE_LIMIT,
    ROUTINE,
    RUBRICS,
    SPAN_ROLES,
    SUBSTANTIVE,
    WITNESS_TYPES,
)


def load_prompts(directory: Path) -> dict:
    """Read templates on the driver so Ray workers need only the template sources."""
    env = Environment(loader=FileSystemLoader(directory), undefined=StrictUndefined, autoescape=select_autoescape())
    env.globals.update(
        span_roles=SPAN_ROLES,
        routine=ROUTINE,
        substantive=SUBSTANTIVE,
        witness_types=WITNESS_TYPES,
        catalog_limit=CATALOG_LIMIT,
        prose_limit=PROSE_LIMIT,
    )
    return {
        "system": {name: env.get_template(f"{name}.jinja").render() for name in RUBRICS},
        "excerpt_guide": env.get_template("excerpt_guide.jinja").render() + "\n",
        **{
            name: (directory / f"{name}.jinja").read_text(encoding="utf-8")
            for name in ("pair", "prose_pair", "documents")
        },
    }


@lru_cache(maxsize=2)
def _template(source: str, documents: str) -> Template:
    env = Environment(
        loader=DictLoader({"documents.jinja": documents}),
        undefined=StrictUndefined,
        autoescape=select_autoescape(default_for_string=False),
    )
    return env.from_string(source)


def _saved_text(value: object) -> str:
    return value if isinstance(value, str) and value.strip() else ""


def prepare_orders(pair: dict, prompts: dict, seed_namespace: str, seed_round: int) -> dict:
    """Align the pair once, then flip the displayed sides for the second call."""
    a, b = _saved_text(pair["text_a"]), _saved_text(pair["text_b"])
    left, right, operations = align_lines(a, b)
    profile = profile_for(left[0], right[0], operations)
    prose = profile == "separate_prose_passages"
    ab = {"text_a": a, "text_b": b}
    context = cited_spans(ab, keep_label_with_rows=prose or profile == "single_local_edit")
    indexes = {side: search_index(ab[f"text_{side}"]) for side in "ab"}
    if prose:
        context["change_groups"] = add_counterparts(ab, aligned_groups(left, right, operations, **context), indexes)
    excerpts = {
        side: short_changes(ab[f"text_{side}"], context[f"spans_{side}"], ab[f"text_{other}"], indexes[other])
        for side, other in ("ab", "ba")
    }
    reverse_context = {}
    reverse_excerpts = {}
    for side, other in ("ab", "ba"):
        reverse_context[f"spans_{side}"] = [
            {**span, "side": side, "id": side.upper() + span["id"][1:]} for span in context[f"spans_{other}"]
        ]
        reverse_excerpts[side] = [
            {**excerpt, "parent": side.upper() + excerpt["parent"][1:]} for excerpt in excerpts[other]
        ]
    if prose:
        reverse_context["change_groups"] = aligned_groups(
            right, left, reverse_operations(operations), **reverse_context
        )

    template = _template(prompts["prose_pair" if prose else "pair"], prompts["documents"])
    seed_key = f"{seed_namespace}:{pair['pair_id']}:{seed_round}".encode()
    prepared = {
        "seed": int(hashlib.sha256(seed_key).hexdigest()[:8], 16) % 2147483647,
        "source_profile": profile,
        "missing_text": not (a and b),
    }
    for order, spans, quotes in (("ab", context, excerpts), ("ba", reverse_context, reverse_excerpts)):
        first, second = order
        prompt = template.render(
            anchor_limit=MAX_ANCHOR_CHARS, text_a=ab[f"text_{first}"], text_b=ab[f"text_{second}"], **spans
        )
        if any(quotes.values()):
            prompt += "\n\n" + prompts["excerpt_guide"] + json.dumps(quotes, ensure_ascii=False, indent=2)
        prepared[f"prompt_{order}"] = prompt
        prepared[f"citations_{order}"] = [
            {key: span[key] for key in ("id", "side", "start", "end", "text")}
            for side in "ab"
            for span in spans[f"spans_{side}"]
        ]
    return prepared
