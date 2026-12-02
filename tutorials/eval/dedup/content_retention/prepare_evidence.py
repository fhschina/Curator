# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: ANN001, ANN202, PLR2004, RUF001, S101

"""Prepare traceable evidence from original document pairs for the retention judge."""

import re
from collections import Counter
from difflib import SequenceMatcher
from itertools import accumulate, pairwise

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
_STATEMENT_BOUNDARY = re.compile(r"\r\n|[\n\r\u0085\u2028\u2029]|(?<=[.!?])[^\S\r\n]+|(?<=[。！？])")
_SENTENCE_END = re.compile(r"(?<=[.!?。！？])\s+|[。！？]")
_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+|(?<=[。！？])")
MAX_LENGTH = 160
MAX_PER_SIDE = 8


def _one_local_change(a, b):
    for source, target in ((a, b), (b, a)):
        align = SequenceMatcher(None, source, target, autojunk=False).get_opcodes()
        changes = [(i1 - i0, j1 - j0) for op, i0, i1, j0, j1 in align if op != "equal"]
        if len(changes) != 1 or max(changes[0]) != 1 or not any(op[0] == "equal" for op in align):
            return False
    return True


def _catalog_form(lines, differences):
    changed = [lines[index] for index in differences]
    if not any(_PRICE.fullmatch(line) for line in changed):
        return False
    title_mentions = Counter(
        headline
        for headline, price in pairwise(lines)
        if len(headline) <= 120 and not headline.endswith((".", "!", "?", ":")) and _PRICE.fullmatch(price)
    )
    return all(
        _PRICE.fullmatch(line)
        or _ITEM_CODE.fullmatch(line)
        or line.casefold() in _SHOP_CONTROLS
        or title_mentions[line] >= 2
        for line in changed
    )


def profile_for(text_a: str, text_b: str) -> str:
    a, b = ([line.strip() for line in text.splitlines() if line.strip()] for text in (text_a, text_b))
    if _one_local_change(a, b):
        if len(a) != len(b):
            return "catalog_form"
        return "single_local_edit"
    shapes = []
    for source, target in ((a, b), (b, a)):
        align = SequenceMatcher(None, source, target, autojunk=False).get_opcodes()
        if not any(op[0] == "equal" for op in align):
            return "general"
        indexes = [index for op, start, end, _, _ in align if op != "equal" for index in range(start, end)]
        if _catalog_form(source, indexes):
            return "catalog_form"
        shapes.append(
            sum(
                source[index].endswith((".", "!", "?", "。", "！", "？"))
                and sum(ch.isalpha() for ch in source[index]) >= 26
                for index in indexes
            )
        )
    if min(shapes) >= 1 and max(shapes) >= 2:
        return "separate_prose_passages"
    return "general"


def _line_alignment(text_a, text_b):
    lines_a, lines_b = (text.splitlines(keepends=True) for text in (text_a, text_b))
    offsets_a, offsets_b = (list(accumulate(map(len, lines), initial=0)) for lines in (lines_a, lines_b))
    operations = SequenceMatcher(None, lines_a, lines_b, autojunk=False).get_opcodes()
    return lines_a, lines_b, offsets_a, offsets_b, operations


def _changed_passages(text_a, text_b):
    """Return original character spans for nonmatching lines in each document."""
    lines_a, lines_b, offsets_a, offsets_b, operations = _line_alignment(text_a, text_b)
    seen_a, seen_b = set(lines_a), set(lines_b)
    spans_a, spans_b = [], []
    for kind, a0, a1, b0, b1 in operations:
        if kind == "equal":
            continue
        for text, lines, offsets, start, end, seen, spans in (
            (text_a, lines_a, offsets_a, a0, a1, seen_b, spans_a),
            (text_b, lines_b, offsets_b, b0, b1, seen_a, spans_b),
        ):
            # An exact line present on both sides can be covered after reordering.
            for index in range(start, end):
                if not lines[index].strip() or lines[index] in seen:
                    continue
                begin, stop = offsets[index], offsets[index + 1]
                if spans and spans[-1]["end"] == begin:
                    begin = spans.pop()["start"]
                spans.append({"start": begin, "end": stop, "text": text[begin:stop]})
    return {"spans_a": spans_a, "spans_b": spans_b}


def _has_label_and_rows(text, start, begin, stop):
    label = text[start:begin].partition("\n")[0].strip()
    row = text[begin:stop].strip()
    return (
        0 < len(label) <= 85
        and label.endswith((":", "："))
        and 0 < len(row) <= 80
        and "\n" not in row
        and not any(mark in row for mark in (":", "：", ".", "!", "?", "。"))
    )


def _display_ranges(text, changed, merge_paragraph_gaps, keep_label_with_rows):
    ranges = []
    for span in changed:
        begin, stop = span["start"], span["end"]
        if ranges:
            prior, previous_end = ranges[-1]
            gap = text[previous_end:begin]
            labelled_rows = keep_label_with_rows and _has_label_and_rows(text, prior, begin, stop)
            if (merge_paragraph_gaps or labelled_rows) and len(gap) <= 3 and not gap.strip():
                begin = ranges.pop()[0]
        ranges.append((begin, stop))
    if not ranges and text.strip():
        start = len(text) - len(text.lstrip())
        ranges = [(start, len(text.rstrip()))]
    for start, end in ranges:
        if end - start <= 700:
            yield start, end
            continue
        boundaries = [start + m.end() for m in _SENTENCE_END.finditer(text[start:end])]
        if not boundaries or boundaries[-1] < end:
            boundaries.append(end)
        begin = start
        for i, stop in enumerate(boundaries):
            if stop - begin >= 350 or i == len(boundaries) - 1:
                yield begin, stop
                begin = stop


def _cited_spans(item, merge_paragraph_gaps=True, keep_label_with_rows=False):
    differences = _changed_passages(item["text_a"], item["text_b"])
    result = {}
    for side in "ab":
        text = item[f"text_{side}"]
        ranges = _display_ranges(text, differences[f"spans_{side}"], merge_paragraph_gaps, keep_label_with_rows)
        citations = [
            {"id": f"{side.upper()}{index}", "start": begin, "end": end, "text": text[begin:end]}
            for index, (begin, end) in enumerate(ranges, 1)
        ]
        result[f"spans_{side}"] = citations
    return result


def _aligned_groups(pair, spans_a, spans_b):
    a, _, a_offsets, b_offsets, operations = _line_alignment(pair["text_a"], pair["text_b"])
    unused = {"a": iter(spans_a), "b": iter(spans_b)}
    current = {side: next(items, None) for side, items in unused.items()}

    def take(side, end):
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
        before = a[a0 - 1].strip()[-160:] if i and operations[i - 1][0] == "equal" else ""
        after = a[a1].strip()[:160] if i + 1 < len(operations) and operations[i + 1][0] == "equal" else ""
        groups.append({"a": left, "b": right, "before": before, "after": after})
    remaining_a = take("a", len(pair["text_a"]))
    remaining_b = take("b", len(pair["text_b"]))
    if remaining_a or remaining_b:
        groups.append({"a": remaining_a, "b": remaining_b, "before": "", "after": ""})
    assert [span["id"] for group in groups for span in group["a"]] == [span["id"] for span in spans_a]
    assert [span["id"] for group in groups for span in group["b"]] == [span["id"] for span in spans_b]
    return groups


def statement_spans(task: dict, side: str) -> dict[str, dict]:
    text = task[f"text_{side}"]
    statements = {}
    for parent, span in task["citations"].items():
        if parent[0].lower() != side:
            continue
        source = text[span["start"] : span["end"]]
        assert source == span["text"]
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
    letters = "".join(char for char in text.casefold() if char.isalnum())
    return {letters[i : i + 3] for i in range(len(letters) - 2)}


def _ranges(text):
    offset = 0
    for line in text.splitlines(keepends=True):
        start = offset
        offset += len(line)
        visible = line.strip()
        if not visible:
            continue
        start += len(line) - len(line.lstrip())
        end = start + len(visible)
        if len(visible) <= 450:
            yield start, end
            continue
        # Keep long lines traceable while making each excerpt short enough
        # to compare. Prefer an existing sentence break before the limit.
        breaks = [start + match.end() for match in _SENTENCE_BREAK.finditer(visible)]
        breaks.append(end)
        while start < end:
            limit = min(end, start + 450)
            stop = max((point for point in breaks if start < point <= limit), default=limit)
            yield start, stop
            start = stop


def search_index(text: str) -> list[tuple[int, int, set[str]]]:
    return [(start, end, key) for start, end in _ranges(text) if (key := letter_grams(text[start:end]))]


def _matching_excerpt(source, other_text, index):
    grams = letter_grams(source)
    best = None
    best_score = 0.18
    for start, end, key in index:
        score = 2 * len(grams & key) / (len(grams) + len(key))
        if score > best_score:
            best = {"start": start, "end": end, "text": other_text[start:end]}
            best_score = score
    return best


def _add_counterparts(pair, change_groups):
    indexes = {side: search_index(pair[f"text_{side}"]) for side in "ab"}
    for group in change_groups:
        for side, other in (("a", "b"), ("b", "a")):
            for span in group[side]:
                span["nearby_counterpart"] = _matching_excerpt(
                    span["text"],
                    pair[f"text_{other}"],
                    indexes[other],
                )
    return change_groups


def _normalized(text):
    return " ".join(text.casefold().split())


def _short_changes(task, side, other):
    opposite = _normalized(task[f"text_{other}"])
    candidates = {}
    statements = list(statement_spans(task, side).values())
    for span in statements:
        quote = span["text"]
        if len(quote) <= MAX_LENGTH and any(char.isalnum() for char in quote):
            key = _normalized(quote)
            if key not in opposite:
                candidates.setdefault(key, span)

    def priority(span):
        quote = span["text"]
        # Labels and numbers gain visibility without deciding if they matter.
        return (not any(char.isdigit() or char in ":：" for char in quote), span["start"])

    selected = sorted(candidates.values(), key=priority)[:MAX_PER_SIDE]
    other_text = task[f"text_{other}"]
    index = search_index(other_text)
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


def prepare_evidence(pair: dict, profile: str) -> tuple[dict, dict, dict]:
    """Build prompt context, citation lookup, and excerpts for one display order."""
    label_with_rows = profile in _LABEL_WITH_ROWS
    context = _cited_spans(pair, not label_with_rows, label_with_rows)
    citations = {span["id"]: span for options in context.values() for span in options}
    if profile == "separate_prose_passages":
        context["change_groups"] = _add_counterparts(pair, _aligned_groups(pair, **context))
    source = {**pair, "citations": citations}
    excerpts = {side: _short_changes(source, side, other) for side, other in ("ab", "ba")}
    return context, citations, excerpts
