# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: ANN001, ANN202, C901, PLR0912, PLR0915, PLR2004

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import requests

KEEP_DECISIONS = {
    "A": ("SUBSET", "yes", "no"),
    "B": ("SUBSET", "no", "yes"),
    "either": ("DUPLICATE", "yes", "yes"),
    "both": ("DISTINCT", "no", "no"),
    "review": ("UNSURE", "unresolved", "unresolved"),
}


def sha(value):
    return hashlib.sha256(value.encode() if isinstance(value, str) else value).hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def orient(item, swapped):
    result = dict(item)
    if swapped:
        for a, b in [("text_a", "text_b"), ("document_a_completeness", "document_b_completeness")]:
            result[a], result[b] = result[b], result[a]
    return result


def canonical(keep, swapped=False):
    if not isinstance(keep, str) or keep not in KEEP_DECISIONS:
        return None
    if swapped and keep in {"A", "B"}:
        keep = "B" if keep == "A" else "A"
    label, a, b = KEEP_DECISIONS[keep]
    return {"label": label, "a_can_replace_b": a, "b_can_replace_a": b}


def audit(content, task):
    errors, notes = [], []
    try:
        obj = json.loads(content)
    except (ValueError, TypeError) as exc:
        return None, ["invalid_json:" + str(exc)], notes
    if not isinstance(obj, dict):
        return None, ["output_not_object"], notes
    required = {"additional_content_a", "additional_content_b", "routine_differences", "reason", "keep"}
    errors.extend("missing_field:" + k for k in sorted(required - obj.keys()))
    errors.extend("unexpected_field:" + k for k in sorted(obj.keys() - required))
    keep = obj.get("keep")
    if not isinstance(keep, str) or keep not in KEEP_DECISIONS:
        errors.append("invalid_keep")
    if not isinstance(obj.get("reason"), str) or not obj["reason"].strip():
        errors.append("missing_reason")

    def quote_check(quote, side, location):
        if not isinstance(quote, str) or not quote.strip():
            errors.append("missing_quote:" + location)
        elif quote not in task[f"text_{side}"]:
            if " ".join(quote.split()) in " ".join(task[f"text_{side}"].split()):
                notes.append("whitespace_normalized_quote:" + location)
            else:
                errors.append("unverified_quote:" + location)

    protected = {"a": set(), "b": set()}
    for side in ["a", "b"]:
        additions = obj.get(f"additional_content_{side}")
        if not isinstance(additions, list):
            errors.append("invalid_additional_content:" + side)
            continue
        for i, addition in enumerate(additions):
            location = f"{side}:{i}"
            if not isinstance(addition, dict) or set(addition) != {"quote", "contribution"}:
                errors.append("invalid_contribution_object:" + location)
                continue
            quote_check(addition["quote"], side, location)
            if isinstance(addition["quote"], str):
                protected[side].add(" ".join(addition["quote"].split()))
            if not isinstance(addition["contribution"], str) or not addition["contribution"].strip():
                errors.append("missing_contribution:" + location)
    routine = obj.get("routine_differences")
    if not isinstance(routine, list):
        errors.append("invalid_routine_differences")
    else:
        for i, difference in enumerate(routine):
            if not isinstance(difference, dict) or set(difference) != {"quote_a", "quote_b", "reason"}:
                errors.append(f"invalid_routine_object:{i}")
                continue
            if difference["quote_a"] is None and difference["quote_b"] is None:
                errors.append(f"empty_routine_evidence:{i}")
            if not isinstance(difference["reason"], str) or not difference["reason"].strip():
                errors.append(f"missing_routine_reason:{i}")
            for side in ["a", "b"]:
                quote = difference[f"quote_{side}"]
                if quote is not None:
                    quote_check(quote, side, f"routine:{i}:{side}")
                    if isinstance(quote, str) and " ".join(quote.split()) in protected[side]:
                        errors.append(f"contradictory_evidence:{side}:{i}")
    a, b = obj.get("additional_content_a"), obj.get("additional_content_b")
    if keep == "either" and (a or b):
        errors.append("either_with_protected_additions")
    if keep == "A" and (not a or b):
        errors.append("keep_a_addition_incoherence")
    if keep == "B" and (not b or a):
        errors.append("keep_b_addition_incoherence")
    if (
        any(task.get(f"document_{side}_completeness", "").startswith("truncated") for side in ["a", "b"])
        and keep != "review"
    ):
        errors.append("decision_with_incomplete_evidence")
    return obj, errors, notes


def post_with_retry(endpoint, payload, timeout=(10, 600), retry_delay=1):
    attempts, body, failure = [], None, None
    for attempt in range(2):
        failure = None
        try:
            response = requests.post(endpoint, json=payload, timeout=timeout)
            try:
                body = response.json()
            except ValueError:
                body = {"raw_text": response.text}
            attempts.append(
                {
                    "http_status": response.status_code,
                    "elapsed_seconds": response.elapsed.total_seconds(),
                    "response": body,
                }
            )
            if response.status_code >= 500 and attempt == 0:
                time.sleep(retry_delay)
                continue
            if response.status_code != 200:
                failure = f"http_{response.status_code}"
            break
        except requests.RequestException as exc:
            failure = str(exc)
            attempts.append({"network_error": failure})
            if attempt == 0:
                time.sleep(retry_delay)
    return body, failure, attempts
