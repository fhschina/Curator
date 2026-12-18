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

"""Compare the judge's decisions with fuzzy deduplication and report pairs needing review."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from loguru import logger

from nemo_curator.stages.text.io.reader.jsonl import JsonlReaderStage
from nemo_curator.stages.text.io.reader.parquet import ParquetReaderStage
from nemo_curator.utils.file_utils import get_all_file_paths_under

RETENTION_COLUMN = "retention_decision"
_VERDICTS = ("duplicate", "not_duplicate", "unresolved", "order_inconsistent")
_DISAGREEMENT_COLUMNS = [
    "pair_id",
    "pair_type",
    "expected_duplicate",
    "verdict",
    "doc_id_a",
    "doc_id_b",
    RETENTION_COLUMN,
]


def _verdict(pair_type: str, decision: dict) -> str:
    directions = {decision["a_can_replace_b"]}
    if pair_type != "keeper_removed":
        directions.add(decision["b_can_replace_a"])
    if "yes" in directions:
        return "duplicate"
    if directions == {"no"}:
        return "not_duplicate"
    return "order_inconsistent" if "order_inconsistent" in directions else "unresolved"


def annotate(df: pd.DataFrame) -> pd.DataFrame:
    """Compare each retention decision with the fuzzy-dedup label from Step 3."""
    required = {"pair_id", "pair_type", "expected_duplicate", "doc_id_a", "doc_id_b", RETENTION_COLUMN}
    if missing := sorted(required.difference(df.columns)):
        msg = f"Missing columns {missing}. Point --judge-output-path at the judged pairs from Step 4."
        raise ValueError(msg)
    decisions = df[RETENTION_COLUMN]
    for pair_id, row in zip(df["pair_id"], decisions, strict=True):
        if not (
            isinstance(row, dict)
            and isinstance(row.get("missing_text"), bool)
            and all(
                row.get(key) in ("yes", "no", "order_inconsistent", "unresolved")
                for key in ("a_can_replace_b", "b_can_replace_a")
            )
        ):
            msg = f"Invalid retention_decision for pair {pair_id!r}. Expected both directions and missing_text from Step 4."
            raise ValueError(msg)

    df = df.copy()
    df["verdict"] = [_verdict(kind, row) for kind, row in zip(df["pair_type"], decisions, strict=True)]
    df["missing_text"] = decisions.map(lambda row: row["missing_text"])
    df["needs_review"] = df["missing_text"] | df["verdict"].isin(["unresolved", "order_inconsistent"])
    duplicate_expected = df["expected_duplicate"].astype(bool)
    df["is_disagreement"] = ~df["needs_review"] & (duplicate_expected != df["verdict"].eq("duplicate"))
    return df


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Report disagreement among decided pairs and review coverage across all pairs of each type."""
    rows = []

    for pair_type, group in df.groupby("pair_type"):
        total = len(group)
        num_for_review = int(group["needs_review"].sum())
        num_decided = total - num_for_review
        verdicts = group.loc[~group["missing_text"], "verdict"].value_counts()
        expected = bool(group["expected_duplicate"].iloc[0])
        disagreement_label = "judge_says_not_duplicate_rate" if expected else "judge_says_duplicate_rate"
        num_disagreements = int(group["is_disagreement"].sum())
        rows.append(
            {
                "pair_type": pair_type,
                "num_pairs": total,
                "expected_duplicate": expected,
                "num_missing_text": int(group["missing_text"].sum()),
                **{f"decision_{k}": int(verdicts.get(k, 0)) for k in _VERDICTS},
                "num_for_review": num_for_review,
                "review_rate": num_for_review / total,
                "num_decided": num_decided,
                "num_disagreements": num_disagreements,
                disagreement_label: num_disagreements / num_decided if num_decided else float("nan"),
            }
        )

    return pd.DataFrame(rows)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--judge-output-path", required=True, help="Step 4 JSONL or Parquet directory.")
    parser.add_argument("--disagreements-output", help="JSONL file for conclusive disagreements and evidence.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()

    files = get_all_file_paths_under(args.judge_output_path, keep_extensions=".jsonl")
    if files:
        # Pandas reads long JSON lines containing both full texts and nested evidence without Arrow block limits.
        df = JsonlReaderStage().read_data(files, read_kwargs={"engine": "pandas"})
    elif files := get_all_file_paths_under(args.judge_output_path, keep_extensions=".parquet"):
        df = ParquetReaderStage().read_data(files)
    else:
        msg = f"No JSONL or Parquet files found under {args.judge_output_path}"
        raise FileNotFoundError(msg)

    df = annotate(df)
    print(summarize(df).to_string(index=False))
    logger.info("Inspect the evidence for disagreements before drawing conclusions about deduplication accuracy.")
    if args.disagreements_output:
        path = Path(args.disagreements_output)
        path.parent.mkdir(parents=True, exist_ok=True)
        disagreements = df.loc[df["is_disagreement"], _DISAGREEMENT_COLUMNS]
        disagreements.to_json(path, orient="records", lines=True, force_ascii=False)
        logger.info(f"Wrote {len(disagreements)} disagreeing pairs to {path}")


if __name__ == "__main__":
    main()
