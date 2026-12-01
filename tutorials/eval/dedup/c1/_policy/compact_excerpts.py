# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: ANN001, ANN202, RUF001

"""Make short original changes easy to find in the main judge's input."""

import json

from .counterpart_excerpts import _matching_excerpt, _search_index
from .judge_runtime import sha
from .source_statements import statement_spans

MAX_LENGTH = 160
MAX_PER_SIDE = 8
GUIDE = """
Cross-check these short original excerpts against their retrieved opposite
passages and both full documents. Retrieval uses surface wording. A nearby
quote can show a contrast, and a missing quote does not establish a loss.
Read the original heading and identify the operation or rule the value
actually controls. Compare the relevant subject, constraint and outcome.

A part's package dimensions are ordinary catalog fields; an explicit
size requirement on a port can change which equipment connects. For the
same offered service, an optional message, occasion category or date
chosen by the customer is an ordinary choice. An actual opening window,
effective cutoff or binding prerequisite changes when or how the service
is available. Infer no restriction from a title or generic form control.
Use the original parent span ID if citing an excerpt. Continue evaluating
the full originals separately for independent substantive prose.
"""


def normalized(text):
    return " ".join(text.casefold().split())


def short_changes(task, side, other, show_local_context):
    opposite = normalized(task[f"text_{other}"])
    candidates = {}
    statements = list(statement_spans(task, side).values())
    for span in statements:
        quote = span["text"]
        if len(quote) <= MAX_LENGTH and any(char.isalnum() for char in quote):
            key = normalized(quote)
            if key not in opposite:
                candidates.setdefault(key, span)

    def priority(span):
        quote = span["text"]
        # Labels and numbers gain visibility without deciding if they matter.
        return (not any(char.isdigit() or char in ":：" for char in quote), span["start"])

    selected = sorted(candidates.values(), key=priority)[:MAX_PER_SIDE]
    other_text = task[f"text_{other}"]
    index = _search_index(other_text)
    locations = {span["start"]: i for i, span in enumerate(statements)}
    excerpts = []
    for span in sorted(selected, key=lambda span: span["start"]):
        item = {
            "parent": span["parent"],
            "start": span["start"],
            "end": span["end"],
            "quote": span["text"],
            "nearby_opposite_excerpt": _matching_excerpt(span["text"], other_text, index),
        }
        index_in_source = locations[span["start"]]
        if show_local_context and index_in_source:
            prior = statements[index_in_source - 1]
            if prior["parent"] == span["parent"] and len(prior["text"]) <= MAX_LENGTH:
                item["preceding_source_excerpt"] = {
                    "start": prior["start"],
                    "end": prior["end"],
                    "text": prior["text"],
                }
        excerpts.append(item)
    return excerpts


def with_compact_excerpts(task, *, show_local_context=False):
    cues = {side: short_changes(task, side, other, show_local_context) for side, other in ("ab", "ba")}
    if not any(cues.values()):
        return task
    base = task["request"]
    system_message, user_message = base["messages"]
    original = user_message["content"]
    content = original + "\n\n" + GUIDE + json.dumps(cues, ensure_ascii=False, indent=2)
    request = {**base, "messages": [system_message, {**user_message, "content": content}]}
    return {
        **task,
        "request": request,
        "primary_original_user_content": original,
        "request_sha256": sha(json.dumps(request, sort_keys=True, ensure_ascii=False)),
    }


def original_request(task):
    if "primary_original_user_content" not in task:
        return task
    base = task["request"]
    system_message, user_message = base["messages"]
    restored = {**user_message, "content": task["primary_original_user_content"]}
    return {**task, "request": {**base, "messages": [system_message, restored]}}
