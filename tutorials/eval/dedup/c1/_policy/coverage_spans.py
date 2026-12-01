# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: ANN001, ANN202

from difflib import SequenceMatcher
from itertools import accumulate


def changed_passages(text_a, text_b):
    """Return original character spans for nonmatching lines in each document."""
    lines_a, lines_b = (text.splitlines(keepends=True) for text in (text_a, text_b))
    offsets_a, offsets_b = (list(accumulate(map(len, lines), initial=0)) for lines in (lines_a, lines_b))
    seen_a, seen_b = set(lines_a), set(lines_b)
    spans_a, spans_b = [], []
    for kind, a0, a1, b0, b1 in SequenceMatcher(None, lines_a, lines_b, autojunk=False).get_opcodes():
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
