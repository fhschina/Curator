# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: ANN001, ANN202, PLR2004, RUF001

"""The frozen V7 choice of comparison profiles from original document structure."""

import re
from collections import Counter
from difflib import SequenceMatcher
from itertools import pairwise


def one_local_change(a, b):
    for source, target in ((a, b), (b, a)):
        align = SequenceMatcher(None, source, target, autojunk=False).get_opcodes()
        changes = [(i1 - i0, j1 - j0) for op, i0, i1, j0, j1 in align if op != "equal"]
        if len(changes) != 1 or max(changes[0]) != 1 or not any(op[0] == "equal" for op in align):
            return False
    return True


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


def catalog_form(lines, differences):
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


def profile_for(text_a, text_b):
    a, b = ([line.strip() for line in text.splitlines() if line.strip()] for text in (text_a, text_b))
    if one_local_change(a, b):
        if len(a) != len(b):
            return "catalog_form"
        return "single_local_edit"
    shapes = []
    for source, target in ((a, b), (b, a)):
        align = SequenceMatcher(None, source, target, autojunk=False).get_opcodes()
        if not any(op[0] == "equal" for op in align):
            return "general"
        indexes = [index for op, start, end, _, _ in align if op != "equal" for index in range(start, end)]
        if catalog_form(source, indexes):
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
