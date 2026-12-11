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

"""Prepare traceable evidence from original document pairs for the retention judge."""

import hashlib
import json
import re
from collections import Counter
from collections.abc import Iterator
from difflib import SequenceMatcher
from functools import lru_cache
from itertools import accumulate, pairwise

from jinja2 import Environment, StrictUndefined, Template, select_autoescape

from nemo_curator.stages.text.utils.text_utils import get_ngrams

from .evidence import bound_response_format

ExcerptIndex = list[tuple[int, int, set[str]]]


@lru_cache(maxsize=16)
def _template(source: str) -> Template:
    return Environment(
        undefined=StrictUndefined, autoescape=select_autoescape(enabled_extensions=(), default_for_string=False)
    ).from_string(source)


_LABEL_WITH_ROWS = {"single_local_edit", "separate_prose_passages"}
_PRICE = re.compile(r"(?i)(?:[$€£¥]\s*\d+(?:[.,]\d{1,2})?|\d+(?:[.,]\d{1,2})?\s*(?:USD|CAD|EUR|GBP|AUD))")
_ITEM_CODE = re.compile(r"(?i)SKU\s*:\s*[A-Z0-9][A-Z0-9._/-]{1,40}")
_SHOP_CONTROLS = {
    "choose variants",
    "select title",
    "default title",
    "quantity",
    "add to cart",
    "free shipping",
    "fast delivery",
}
_STATEMENT_BOUNDARY = re.compile(r"\r\n|[\n\r\u0085\u2028\u2029]|(?<=[.!?])[^\S\r\n]+|(?<=[。\uff01\uff1f])")
_SENTENCE_END = re.compile(r"(?<=[.!?。\uff01\uff1f])\s+|[。\uff01\uff1f]")
_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+|(?<=[。\uff01\uff1f])")
MAX_STATEMENT_CHARS = 160
MAX_ANCHOR_CHARS = 160
MAX_PER_SIDE = 8
MIN_TRIGRAM_SIMILARITY = 0.18
MAX_EXCERPT_WINDOW = 450
MIN_SPAN_CHUNK = 350
MAX_SPAN_CHARS = 700
MAX_PARAGRAPH_GAP = 3
MAX_ROW_CHARS = 80
MAX_LABEL_CHARS = 85
MIN_PROSE_LETTERS = 26
MAX_CATALOG_HEADING = 120
MIN_REPEATED_TITLES = 2
MIN_DISTINCT_PROSE_LINES = 2


def _one_local_change(alignments: list[list[tuple]]) -> bool:
    for align in alignments:
        changes = [(i1 - i0, j1 - j0) for op, i0, i1, j0, j1 in align if op != "equal"]
        if len(changes) != 1 or max(changes[0]) != 1 or not any(op[0] == "equal" for op in align):
            return False
    return True


def _catalog_form(lines: list[str], differences: list[int]) -> bool:
    changed = [lines[index] for index in differences]
    if not any(_PRICE.fullmatch(line) for line in changed):
        return False
    title_mentions = Counter(
        headline
        for headline, price in pairwise(lines)
        if len(headline) <= MAX_CATALOG_HEADING
        and not headline.endswith((".", "!", "?", ":"))
        and _PRICE.fullmatch(price)
    )
    return all(
        _PRICE.fullmatch(line)
        or _ITEM_CODE.fullmatch(line)
        or line.casefold() in _SHOP_CONTROLS
        or title_mentions[line] >= MIN_REPEATED_TITLES
        for line in changed
    )


def profile_for(text_a: str, text_b: str) -> str:
    a, b = ([line.strip() for line in text.splitlines() if line.strip()] for text in (text_a, text_b))
    alignments = [SequenceMatcher(None, left, right, autojunk=False).get_opcodes() for left, right in ((a, b), (b, a))]
    if _one_local_change(alignments):
        if len(a) != len(b):
            return "catalog_form"
        return "single_local_edit"
    shapes = []
    for source, align in zip((a, b), alignments, strict=True):
        if not any(op[0] == "equal" for op in align):
            return "general"
        indexes = [index for op, start, end, _, _ in align if op != "equal" for index in range(start, end)]
        if _catalog_form(source, indexes):
            return "catalog_form"
        shapes.append(
            sum(
                source[index].endswith((".", "!", "?", "。", "\uff01", "\uff1f"))
                and sum(ch.isalpha() for ch in source[index]) >= MIN_PROSE_LETTERS
                for index in indexes
            )
        )
    if min(shapes) >= 1 and max(shapes) >= MIN_DISTINCT_PROSE_LINES:
        return "separate_prose_passages"
    return "general"


def _line_alignment(text_a: str, text_b: str) -> tuple:
    lines_a, lines_b = (text.splitlines(keepends=True) for text in (text_a, text_b))
    offsets_a, offsets_b = (list(accumulate(map(len, lines), initial=0)) for lines in (lines_a, lines_b))
    operations = SequenceMatcher(None, lines_a, lines_b, autojunk=False).get_opcodes()
    return lines_a, lines_b, offsets_a, offsets_b, operations


def _changed_passages(text_a: str, text_b: str) -> dict[str, list[dict]]:
    """Return original character spans for nonmatching lines in each document."""
    lines = [text.splitlines(keepends=True) for text in (text_a, text_b)]
    result = {}
    for side, text, source, opposite in (("a", text_a, lines[0], lines[1]), ("b", text_b, lines[1], lines[0])):
        seen = set(opposite)
        spans = []
        stop = 0
        for line in source:
            begin, stop = stop, stop + len(line)
            if not line.strip() or line in seen:
                continue
            if spans and spans[-1]["end"] == begin:
                begin = spans.pop()["start"]
            spans.append({"start": begin, "end": stop, "text": text[begin:stop]})
        result[f"spans_{side}"] = spans
    return result


def _has_label_and_rows(text: str, start: int, begin: int, stop: int) -> bool:
    label = text[start:begin].partition("\n")[0].strip()
    row = text[begin:stop].strip()
    return (
        0 < len(label) <= MAX_LABEL_CHARS
        and label.endswith((":", "\uff1a"))
        and 0 < len(row) <= MAX_ROW_CHARS
        and "\n" not in row
        and not any(mark in row for mark in (":", "\uff1a", ".", "!", "?", "。"))
    )


def _display_ranges(text: str, changed: list[dict], keep_label_with_rows: bool) -> Iterator[tuple[int, int]]:
    ranges = []
    for span in changed:
        begin, stop = span["start"], span["end"]
        if ranges:
            prior, previous_end = ranges[-1]
            gap = text[previous_end:begin]
            labelled_rows = keep_label_with_rows and _has_label_and_rows(text, prior, begin, stop)
            if (not keep_label_with_rows or labelled_rows) and len(gap) <= MAX_PARAGRAPH_GAP and not gap.strip():
                begin = ranges.pop()[0]
        ranges.append((begin, stop))
    if not ranges and text.strip():
        start = len(text) - len(text.lstrip())
        ranges = [(start, len(text.rstrip()))]
    for start, end in ranges:
        if end - start <= MAX_SPAN_CHARS:
            yield start, end
            continue
        boundaries = [start + m.end() for m in _SENTENCE_END.finditer(text[start:end])]
        if not boundaries or boundaries[-1] < end:
            boundaries.append(end)
        begin = start
        for i, stop in enumerate(boundaries):
            if stop - begin >= MIN_SPAN_CHUNK or i == len(boundaries) - 1:
                yield begin, stop
                begin = stop


def _cited_spans(item: dict, keep_label_with_rows: bool) -> dict:
    differences = _changed_passages(item["text_a"], item["text_b"])
    result = {}
    for side in "ab":
        text = item[f"text_{side}"]
        ranges = _display_ranges(text, differences[f"spans_{side}"], keep_label_with_rows)
        citations = [
            {"id": f"{side.upper()}{index}", "start": begin, "end": end, "text": text[begin:end]}
            for index, (begin, end) in enumerate(ranges, 1)
        ]
        result[f"spans_{side}"] = citations
    return result


def _aligned_groups(pair: dict, spans_a: list[dict], spans_b: list[dict]) -> list[dict]:
    a, _, a_offsets, b_offsets, operations = _line_alignment(pair["text_a"], pair["text_b"])
    unused = {"a": iter(spans_a), "b": iter(spans_b)}
    current = {side: next(items, None) for side, items in unused.items()}

    def take(side: str, end: int) -> list[dict]:
        result = []
        while current[side] is not None and current[side]["start"] < end:
            result.append(current[side])
            current[side] = next(unused[side], None)
        return result

    groups = []
    for i, (kind, a0, a1, _b0, b1) in enumerate(operations):
        if kind == "equal":
            continue
        left = take("a", a_offsets[a1])
        right = take("b", b_offsets[b1])
        if not left and not right:
            continue
        before = a[a0 - 1].strip()[-MAX_ANCHOR_CHARS:] if i and operations[i - 1][0] == "equal" else ""
        after = a[a1].strip()[:MAX_ANCHOR_CHARS] if i + 1 < len(operations) and operations[i + 1][0] == "equal" else ""
        groups.append({"a": left, "b": right, "before": before, "after": after})
    remaining_a = take("a", len(pair["text_a"]))
    remaining_b = take("b", len(pair["text_b"]))
    if remaining_a or remaining_b:
        groups.append({"a": remaining_a, "b": remaining_b, "before": "", "after": ""})
    return groups


def statement_spans(task: dict, side: str) -> dict[str, dict]:
    text = task[f"text_{side}"]
    statements = {}
    for parent, span in task["citations"].items():
        if parent[0].lower() != side:
            continue
        source = text[span["start"] : span["end"]]
        start = 0
        stops = [match.end() for match in _STATEMENT_BOUNDARY.finditer(source)]
        for stop in [*stops, len(source)]:
            piece = source[start:stop]
            if piece.strip():
                left = span["start"] + start + len(piece) - len(piece.lstrip())
                right = span["start"] + start + len(piece.rstrip())
                sid = f"{side.upper()}S{len(statements) + 1}"
                statements[sid] = {"start": left, "end": right, "text": text[left:right], "parent": parent}
            start = stop
    return statements


def letter_grams(text: str) -> set[str]:
    letters = [char for char in text.casefold() if char.isalnum()]
    return {"".join(gram) for gram in get_ngrams(letters, 3)}


def _ranges(text: str) -> Iterator[tuple[int, int]]:
    offset = 0
    for line in text.splitlines(keepends=True):
        start = offset
        offset += len(line)
        visible = line.strip()
        if not visible:
            continue
        start += len(line) - len(line.lstrip())
        end = start + len(visible)
        if len(visible) <= MAX_EXCERPT_WINDOW:
            yield start, end
            continue
        # Keep long lines traceable while making each excerpt short enough
        # to compare. Prefer an existing sentence break before the limit.
        breaks = [start + match.end() for match in _SENTENCE_BREAK.finditer(visible)]
        breaks.append(end)
        while start < end:
            limit = min(end, start + MAX_EXCERPT_WINDOW)
            stop = max((point for point in breaks if start < point <= limit), default=limit)
            yield start, stop
            start = stop


def search_index(text: str) -> ExcerptIndex:
    return [(start, end, key) for start, end in _ranges(text) if (key := letter_grams(text[start:end]))]


def _matching_excerpt(source: str, other_text: str, index: ExcerptIndex) -> dict | None:
    grams = letter_grams(source)
    best = None
    best_score = MIN_TRIGRAM_SIMILARITY
    for start, end, key in index:
        score = 2 * len(grams & key) / (len(grams) + len(key))
        if score > best_score:
            best = {"start": start, "end": end, "text": other_text[start:end]}
            best_score = score
    return best


def _add_counterparts(pair: dict, change_groups: list[dict], indexes: dict[str, ExcerptIndex]) -> list[dict]:
    for group in change_groups:
        for side, other in (("a", "b"), ("b", "a")):
            for span in group[side]:
                span["nearby_counterpart"] = _matching_excerpt(
                    span["text"],
                    pair[f"text_{other}"],
                    indexes[other],
                )
    return change_groups


def _normalized(text: str) -> str:
    return " ".join(text.casefold().split())


def _short_changes(task: dict, side: str, other: str, index: ExcerptIndex) -> list[dict]:
    opposite = _normalized(task[f"text_{other}"])
    candidates = {}
    statements = list(statement_spans(task, side).values())
    for span in statements:
        quote = span["text"]
        if len(quote) <= MAX_STATEMENT_CHARS and any(char.isalnum() for char in quote):
            key = _normalized(quote)
            if key not in opposite:
                candidates.setdefault(key, span)

    def priority(span: dict) -> tuple[bool, int]:
        quote = span["text"]
        # Labels and numbers gain visibility without deciding if they matter.
        return (not any(char.isdigit() or char in ":\uff1a" for char in quote), span["start"])

    selected = sorted(candidates.values(), key=priority)[:MAX_PER_SIDE]
    other_text = task[f"text_{other}"]
    excerpts = []
    for span in sorted(selected, key=lambda span: span["start"]):
        item = {
            "parent": span["parent"],
            "start": span["start"],
            "end": span["end"],
            "quote": span["text"],
            "nearby_opposite_excerpt": _matching_excerpt(span["text"], other_text, index),
        }
        excerpts.append(item)
    return excerpts


def render_orders(
    rows: list[dict], rubric: dict, excerpt_guide: str, seed_namespace: str, seed_round: int = 1
) -> list[dict]:
    """Share source spans and retrieved excerpts; render each display order with its own citation IDs."""
    ab, ba = rows
    profile = ab["source_profile"]
    context = _cited_spans(ab, profile in _LABEL_WITH_ROWS)
    citations = {span["id"]: span for spans in context.values() for span in spans}
    indexes = {side: search_index(ab[f"text_{side}"]) for side in "ab"}
    if profile == "separate_prose_passages":
        context["change_groups"] = _add_counterparts(ab, _aligned_groups(ab, **context), indexes)
    source = {**ab, "citations": citations}
    excerpts = {side: _short_changes(source, side, other, indexes[other]) for side, other in ("ab", "ba")}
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
        # Ties between repeated lines can produce different anchors when the display order is reversed.
        reverse_context["change_groups"] = _aligned_groups(ba, **reverse_context)

    seed_key = f"{seed_namespace}:{ab['pair_id']}:{seed_round}".encode()
    seed = int(hashlib.sha256(seed_key).hexdigest()[:8], 16) % 2147483647
    prepared = []
    for row, spans, quotes in zip(rows, (context, reverse_context), (excerpts, reverse_excerpts), strict=True):
        citations = {span["id"]: span for side in "ab" for span in spans[f"spans_{side}"]}
        prompt = _template(rubric["pair"]).render(**row, **spans)
        if any(quotes.values()):
            prompt += "\n\n" + excerpt_guide + json.dumps(quotes, ensure_ascii=False, indent=2)
        request = {
            "messages": [{"role": "system", "content": rubric["system"]}, {"role": "user", "content": prompt}],
            "seed": seed,
            "response_format": bound_response_format(rubric["schema"], citations, row),
        }
        prepared.append(
            {
                "request": request,
                "audit": {**row, "citations": citations, "response_format": request["response_format"], "seed": seed},
            }
        )
    return prepared
