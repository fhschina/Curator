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

"""Choose the rubric from the pattern of aligned lines in the two documents."""

import re
from collections import Counter
from itertools import pairwise

from content_retention.alignment import reverse_operations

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
MIN_PROSE_LETTERS = 26
MAX_CATALOG_HEADING = 120
MIN_REPEATED_TITLES = 2
MIN_DISTINCT_PROSE_LINES = 2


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


def profile_for(a: list[str], b: list[str], operations: list[tuple]) -> str:
    if _one_local_change(operations):
        if len(a) != len(b):
            return "catalog_form"
        return "single_local_edit"
    shapes = []
    for source, align in ((a, operations), (b, reverse_operations(operations))):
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
