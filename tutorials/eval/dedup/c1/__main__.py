# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Evaluate extracted document pairs with the frozen C1 judge."""

from __future__ import annotations

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING

from .engine import INFERENCE, REQUEST_KEYS, build_tasks, evaluate, replay_decision

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator


_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_OUTPUT_FIELDS = (*REQUEST_KEYS, "source_profile", "valid", "audit_errors", "effective_canonical")


def _load_pairs(path: Path) -> Iterator[dict]:
    seen = set()
    with path.open(encoding="utf-8") as src:
        for line_number, line in enumerate(src, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                msg = f"{path}:{line_number}: expected a JSON object"
                raise TypeError(msg)
            pair_id = row.get("review_id", row.get("pair_id"))
            if not isinstance(pair_id, str) or not _ID.fullmatch(pair_id) or pair_id in seen:
                msg = f"{path}:{line_number}: expected a unique filename-safe review_id or pair_id"
                raise ValueError(msg)
            pair = {"review_id": pair_id}
            for side in "ab":
                text = row.get(f"text_{side}")
                complete = row.get(f"document_{side}_completeness", "complete saved extraction")
                if not isinstance(text, str) or not isinstance(complete, str):
                    msg = f"{path}:{line_number}: text_{side} and document_{side}_completeness must be strings"
                    raise TypeError(msg)
                pair.update({f"text_{side}": text, f"document_{side}_completeness": complete})
            seen.add(pair_id)
            yield pair


def _tasks(pairs: Iterable[dict], dataset: str, repeats: int) -> Iterator[dict]:
    for item in pairs:
        yield from build_tasks(item, dataset, repeats)


def _json_line(row: dict) -> str:
    return json.dumps(row, ensure_ascii=True) + "\n"


def run(tasks: Iterator[dict], output: Path, endpoint: str, concurrency: int) -> int:
    output.mkdir(parents=True)
    evaluate_task = partial(evaluate, endpoint=endpoint.rstrip("/") + "/chat/completions", output=output)
    total = 0
    with (
        ThreadPoolExecutor(max_workers=concurrency) as pool,
        (output / "requests.jsonl").open("w", encoding="utf-8") as requests,
        (output / "decisions.jsonl").open("w", encoding="utf-8") as decisions,
    ):
        while batch := list(islice(tasks, concurrency * 4)):
            for task in batch:
                requests.write(_json_line({k: task[k] for k in (*REQUEST_KEYS, "request")}))
            requests.flush()
            for row in pool.map(evaluate_task, batch):
                decisions.write(_json_line({k: row[k] for k in _OUTPUT_FIELDS}))
                total += 1
            decisions.flush()
    return total


def replay(tasks: Iterator[dict], output: Path) -> int:
    total = 0
    with (
        (output / "requests.jsonl").open(encoding="utf-8") as requests,
        (output / "decisions.jsonl").open(encoding="utf-8") as decisions,
    ):
        for task, request, decision in zip(tasks, requests, decisions, strict=True):
            path = output / "responses" / (task["task_id"] + ".json")
            if json.loads(request) != {k: task[k] for k in (*REQUEST_KEYS, "request")}:
                msg = f"{task['task_id']}: archived request differs from the rendered request"
                raise ValueError(msg)
            row = replay_decision(task, json.loads(path.read_text(encoding="utf-8")))
            if json.loads(decision) != {k: row[k] for k in _OUTPUT_FIELDS}:
                msg = f"{task['task_id']}: archived decision differs from the replayed decision"
                raise ValueError(msg)
            total += 1
    return total


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="JSONL file with original A/B texts")
    parser.add_argument("--output", type=Path, required=True, help="Run archive directory")
    parser.add_argument("--endpoint", help="Model service API root including /v1")
    parser.add_argument("--dataset", default="c1", help="Dataset name for output records")
    parser.add_argument("--repeats", type=int, choices=range(1, INFERENCE["matched_repeats"] + 1), default=1)
    parser.add_argument("--concurrency", type=int, default=INFERENCE["concurrency"])
    parser.add_argument("--replay", action="store_true", help="Verify an existing run without model calls")
    args = parser.parse_args()
    if args.concurrency < 1:
        parser.error("--concurrency must be positive")
    tasks = _tasks(_load_pairs(args.input), args.dataset, args.repeats)
    if args.replay:
        count = replay(tasks, args.output)
    else:
        if not args.endpoint:
            parser.error("--endpoint is required for a new run")
        count = run(tasks, args.output, args.endpoint, args.concurrency)
    print(json.dumps({"judgments": count, "replay": args.replay}))


if __name__ == "__main__":
    main()
