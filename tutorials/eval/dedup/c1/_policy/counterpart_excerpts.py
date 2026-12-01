# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: ANN001, ANN202, PLR2004, RUF001

"""Find raw passages for checking the other source at each changed span."""

import re

_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+|(?<=[。！？])")


def _letter_grams(text):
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


def _search_index(text):
    return [(start, end, key) for start, end in _ranges(text) if (key := _letter_grams(text[start:end]))]


def _matching_excerpt(source, other_text, index):
    grams = _letter_grams(source)
    best = None
    best_score = 0.18
    for start, end, key in index:
        score = 2 * len(grams & key) / (len(grams) + len(key))
        if score > best_score:
            best = {"start": start, "end": end, "text": other_text[start:end]}
            best_score = score
    return best


def add_counterparts(pair, change_groups):
    indexes = {side: _search_index(pair[f"text_{side}"]) for side in "ab"}
    for group in change_groups:
        for side, other in (("a", "b"), ("b", "a")):
            for span in group[side]:
                span["nearby_counterpart"] = _matching_excerpt(
                    span["text"],
                    pair[f"text_{other}"],
                    indexes[other],
                )
    return change_groups
