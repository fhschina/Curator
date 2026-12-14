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

"""Retrieve short counterpart excerpts from the two saved documents."""

import re
from collections.abc import Iterator

from nemo_curator.stages.text.utils.text_utils import get_ngrams

ExcerptIndex = list[tuple[int, int, set[str]]]


_STATEMENT_BOUNDARY = re.compile(r"\r\n|[\n\r\u0085\u2028\u2029]|(?<=[.!?])[^\S\r\n]+|(?<=[。\uff01\uff1f])")
_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+|(?<=[。\uff01\uff1f])")
MAX_STATEMENT_CHARS = 160
MAX_PER_SIDE = 8
MIN_TRIGRAM_SIMILARITY = 0.18
MAX_EXCERPT_WINDOW = 450


def statement_spans(text: str, spans: list[dict]) -> Iterator[dict]:
    for span in spans:
        source = text[span["start"] : span["end"]]
        start = 0
        stops = [match.end() for match in _STATEMENT_BOUNDARY.finditer(source)]
        for stop in [*stops, len(source)]:
            piece = source[start:stop]
            if piece.strip():
                left = span["start"] + start + len(piece) - len(piece.lstrip())
                right = span["start"] + start + len(piece.rstrip())
                yield {"start": left, "end": right, "text": text[left:right], "parent": span["id"]}
            start = stop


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


def add_counterparts(pair: dict, change_groups: list[dict], indexes: dict[str, ExcerptIndex]) -> list[dict]:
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


def short_changes(text: str, spans: list[dict], other_text: str, index: ExcerptIndex) -> list[dict]:
    opposite = _normalized(other_text)
    candidates = {}
    for span in statement_spans(text, spans):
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
