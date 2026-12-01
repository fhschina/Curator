# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: ANN001, ANN202, RUF001, S101

"""Derive traceable sentence and line units from the primary difference spans."""

import re

_STATEMENT_BOUNDARY = re.compile(r"\r\n|[\n\r\u0085\u2028\u2029]|(?<=[.!?])[^\S\r\n]+|(?<=[。！？])")


def statement_spans(task, side):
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
