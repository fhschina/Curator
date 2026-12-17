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

"""Apply the local-edit script coverage rule after validating the model's evidence."""

import re
from collections import Counter

import regex

MIN_LATIN_LETTERS = 35
MIN_OTHER_LETTERS = 12
MIN_SCRIPT_PERCENT = 90

SCRIPT_LETTERS = regex.compile(
    r"(?P<latin>\p{Latin})|(?P<east_asian>[\p{Han}\p{Hiragana}\p{Katakana}\p{Hangul}])"
    r"|(?P<cyrillic>\p{Cyrillic})|(?P<arabic>\p{Arabic})|(?P<devanagari>\p{Devanagari})"
    r"|(?P<greek>\p{Greek})|(?P<hebrew>\p{Hebrew})|(?P<thai>\p{Thai})",
)
BODY_END = re.compile(r"[。\uff01\uff1f]|[.!?؟](?=\s|$)")


def _script_counts(text: str) -> Counter:
    return Counter(m.lastgroup for m in SCRIPT_LETTERS.finditer(text) if m[0].isalpha())


def _body_letter_minimum(script: str) -> int:
    return MIN_LATIN_LETTERS if script == "latin" else MIN_OTHER_LETTERS


def _distinct_body_script(text: str, opposite_scripts: Counter) -> str | None:
    source = text.strip()
    if not source or source.startswith("#") or not BODY_END.search(source):
        return None
    scripts = _script_counts(source)
    if not scripts:
        return None
    script, letters = scripts.most_common(1)[0]
    if (
        letters >= _body_letter_minimum(script)
        and 100 * letters >= MIN_SCRIPT_PERCENT * sum(ch.isalpha() for ch in source)
        and not opposite_scripts[script]
        and any(count >= _body_letter_minimum(other) for other, count in opposite_scripts.items())
    ):
        return script
    return None


def protect_distinct_script(judgment: dict, text_a: str, text_b: str) -> dict[str, str]:
    """Keep the first covered passage in a distinct body script on each otherwise replaceable side."""
    notes = {}
    for side, opposite in (("a", text_b), ("b", text_a)):
        evidence = judgment[side]["evidence"]
        if any(item["kind"] == "retain" for item in evidence):
            continue
        counts = _script_counts(opposite)
        for item in evidence:
            if item["kind"] == "covered" and (script := _distinct_body_script(item["quote"], counts)):
                notes[side] = f"body_script_coverage:{item['span_id']}:{script}"
                break
    return notes
