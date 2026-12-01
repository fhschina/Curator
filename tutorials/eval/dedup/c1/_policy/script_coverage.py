# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: ANN001, ANN202, RUF001

"""Check source coverage for body prose written in a distinct script."""

import re
from collections import Counter

import regex

SCRIPT_LETTERS = regex.compile(
    r"(?P<latin>\p{Latin})|(?P<east_asian>[\p{Han}\p{Hiragana}\p{Katakana}\p{Hangul}])"
    r"|(?P<cyrillic>\p{Cyrillic})|(?P<arabic>\p{Arabic})|(?P<devanagari>\p{Devanagari})"
    r"|(?P<greek>\p{Greek})|(?P<hebrew>\p{Hebrew})|(?P<thai>\p{Thai})",
)
BODY_END = re.compile(r"[。！？]|[.!?؟](?=\s|$)")


def script_counts(text):
    return Counter(m.lastgroup for m in SCRIPT_LETTERS.finditer(text) if m[0].isalpha())


def body_letter_minimum(script):
    return 35 if script == "latin" else 12


def distinct_body_script(text, opposite_scripts):
    source = text.strip()
    if not source or source.startswith("#") or not BODY_END.search(source):
        return None
    scripts = script_counts(source)
    if not scripts:
        return None
    script, letters = scripts.most_common(1)[0]
    if (
        letters >= body_letter_minimum(script)
        and 100 * letters >= 90 * sum(ch.isalpha() for ch in source)
        and not opposite_scripts[script]
        and any(count >= body_letter_minimum(other) for other, count in opposite_scripts.items())
    ):
        return script
    return None
