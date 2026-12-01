# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: ANN001, ANN202, S101

"""Pair original change spans using shared surrounding lines."""

from difflib import SequenceMatcher
from itertools import accumulate


def aligned_groups(pair, spans_a, spans_b):
    a, b = (pair[f"text_{side}"].splitlines(keepends=True) for side in "ab")
    a_offsets, b_offsets = (list(accumulate(map(len, lines), initial=0)) for lines in (a, b))
    operations = SequenceMatcher(None, a, b, autojunk=False).get_opcodes()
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
