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

"""Align a pair once, select its rubric, and locate passages in the original text."""

import re
from collections import Counter
from collections.abc import Iterator
from difflib import SequenceMatcher
from itertools import pairwise
from typing import NamedTuple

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
_SENTENCE_END = re.compile(r"(?<=[.!?。\uff01\uff1f])\s+|[。\uff01\uff1f]")
MIN_SPAN_CHUNK = 350
MAX_SPAN_CHARS = 700
MAX_PARAGRAPH_GAP = 3
MAX_ROW_CHARS = 80
MAX_LABEL_CHARS = 85
MIN_PROSE_LETTERS = 26
MAX_CATALOG_HEADING = 120
MIN_REPEATED_TITLES = 2
MIN_DISTINCT_PROSE_LINES = 2


MAX_ANCHOR_CHARS = 160


class DocumentLines(NamedTuple):
    lines: list[str]
    offsets: list[int]

    @classmethod
    def from_text(cls, text: str) -> "DocumentLines":
        lines, offsets = [], []
        offset = 0
        for raw in text.splitlines(keepends=True):
            if line := raw.strip():
                lines.append(line)
                offsets.append(offset)
            offset += len(raw)
        return cls(lines, [*offsets, len(text)])


class LineAlignment(NamedTuple):
    left: DocumentLines
    right: DocumentLines
    operations: list[tuple]

    @classmethod
    def from_pair(cls, text_a: str, text_b: str) -> "LineAlignment":
        a, b = DocumentLines.from_text(text_a), DocumentLines.from_text(text_b)
        # Choose a stable direction for repeated-line ties, including when the input pair is reversed.
        swap = a.lines > b.lines
        left, right = (b, a) if swap else (a, b)
        aligned = cls(left, right, SequenceMatcher(None, left.lines, right.lines, autojunk=False).get_opcodes())
        return aligned.reversed() if swap else aligned

    def reversed(self) -> "LineAlignment":
        tags = {"replace": "replace", "equal": "equal", "insert": "delete", "delete": "insert"}
        return LineAlignment(
            self.right, self.left, [(tags[tag], b0, b1, a0, a1) for tag, a0, a1, b0, b1 in self.operations]
        )


def _one_local_change(operations: list[tuple]) -> bool:
    changes = [(i1 - i0, j1 - j0) for op, i0, i1, j0, j1 in operations if op != "equal"]
    return len(changes) == 1 and max(changes[0]) == 1 and any(op[0] == "equal" for op in operations)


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


def profile_for(alignment: LineAlignment) -> str:
    a, b = alignment.left.lines, alignment.right.lines
    if _one_local_change(alignment.operations):
        if len(a) != len(b):
            return "catalog_form"
        return "single_local_edit"
    shapes = []
    for source, align in ((a, alignment.operations), (b, alignment.reversed().operations)):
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


def cited_spans(item: dict, keep_label_with_rows: bool) -> dict:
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


def aligned_groups(alignment: LineAlignment, spans_a: list[dict], spans_b: list[dict]) -> list[dict]:
    a, a_offsets = alignment.left
    b_offsets = alignment.right.offsets
    operations = alignment.operations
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
    remaining_a = take("a", a_offsets[-1])
    remaining_b = take("b", b_offsets[-1])
    if remaining_a or remaining_b:
        groups.append({"a": remaining_a, "b": remaining_b, "before": "", "after": ""})
    return groups
