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

"""
Steps 4 and 5 of the fuzzy dedup evaluation: prepare evidence from the document
pairs written by `3_build_pair_dataset.py`, then make and validate a first-pass
judgment for both display orders through DataDesignerStage. Point `models[0].model` in
`judge_config/content_retention.yaml` to the FP8 model weights and size the
server for your GPUs, or supply a compatible running service with `--endpoint`.
For the legacy span-based rubric, pass the output of `4_span_alignment.py` and
select `judge_config/fuzzy_pair_judge.yaml`.

Example:
    python tutorials/eval/dedup/5_run_llm_judge.py \
        --input-path output/dedup_eval/keeper_removed_pairs_raw \
        --output-path output/dedup_eval/judged_pairs
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import TYPE_CHECKING

import ray
from content_retention.engine import INFERENCE
from content_retention.stage import ContentRetentionStage

from nemo_curator.backends.ray_data import RayDataExecutor
from nemo_curator.core.client import RayClient
from nemo_curator.eval.llm_judge import LLMJudgeWorkflow
from nemo_curator.eval.llm_judge.workflow import _load_yaml, _start_inference_server
from nemo_curator.pipeline import Pipeline
from nemo_curator.stages.text.io.reader import JsonlReader
from nemo_curator.stages.text.io.writer import JsonlWriter, ParquetWriter

if TYPE_CHECKING:
    from nemo_curator.stages.base import ProcessingStage
    from nemo_curator.tasks import Task

_TUTORIAL_DIR = Path(__file__).resolve().parent
_DEFAULT_JUDGE_CONFIG = _TUTORIAL_DIR / "judge_config" / "content_retention.yaml"


class _ContentRetentionExecutor(RayDataExecutor):
    def execute(self, stages: list[ProcessingStage], initial_tasks: list[Task] | None = None) -> list[Task]:
        # Checkpoint startup uses a separate Ray session, so package the policy when execution starts.
        with ray.init(
            ignore_reinit_error=True,
            runtime_env={
                "py_modules": [str(_TUTORIAL_DIR / "content_retention")],
                "env_vars": {"RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES": ""},
            },
        ):
            return super().execute(stages, initial_tasks)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    parser.add_argument(
        "--ray-temp-dir",
        default="/tmp/ray",  # noqa: S108
        help="Ray runtime directory (default: /tmp/ray).",
    )

    parser.add_argument(
        "--judge-config",
        default=str(_DEFAULT_JUDGE_CONFIG),
        help="YAML configuration for the judge (default: judge_config/content_retention.yaml).",
    )
    parser.add_argument("--endpoint", help="Existing content-retention model service base URL, including /v1.")
    parser.add_argument(
        "--input-path",
        required=True,
        help="Directory of JSONL pairs from Step 3, or span-aligned pairs for the legacy rubric.",
    )
    parser.add_argument("--output-path", required=True, help="Directory for judged-pair output partitions.")
    parser.add_argument("--output-format", default="jsonl", choices=("jsonl", "parquet"))
    parser.add_argument(
        "--checkpoint-path",
        default=None,
        help="Optional durable Curator checkpoint directory for this pipeline.",
    )

    return parser.parse_args()


def _run_content_retention(args: argparse.Namespace, config: dict) -> None:
    models = config["models"]
    if len(models) != 1 or models[0].get("served_model_name") != INFERENCE["model"]:
        msg = f"The content-retention policy requires one model served as {INFERENCE['model']}."
        raise ValueError(msg)
    server = None
    try:
        endpoint = args.endpoint
        if endpoint is None:
            server = _start_inference_server(config, models, config_path=Path(args.judge_config).resolve())
            endpoint = server.endpoint
        stage = ContentRetentionStage(endpoint=endpoint).with_(
            num_workers=models[0].get("dynamo_model", {}).get("num_replicas", 1)
        )
        writer = JsonlWriter if args.output_format == "jsonl" else ParquetWriter
        pipeline = Pipeline(
            name="dedup_content_retention",
            stages=[JsonlReader(file_paths=args.input_path), stage, writer(path=args.output_path)],
        )
        pipeline.run(executor=_ContentRetentionExecutor(), checkpoint_path=args.checkpoint_path)
    finally:
        if server is not None:
            server.stop()


def main() -> None:
    args = _parse_args()
    config = _load_yaml(Path(args.judge_config))
    use_content_retention = config.get("content_retention", False)
    if args.endpoint and not use_content_retention:
        msg = "--endpoint requires a content-retention judge configuration."
        raise ValueError(msg)

    ray_client = RayClient(ray_temp_dir=args.ray_temp_dir)
    ray_client.start()
    try:
        if use_content_retention:
            _run_content_retention(args, config)
        else:
            LLMJudgeWorkflow(
                judge_config=args.judge_config,
                input_path=args.input_path,
                output_path=args.output_path,
                input_format="jsonl",
                output_format=args.output_format,
                checkpoint_path=args.checkpoint_path,
            ).run()
    finally:
        ray_client.stop()


if __name__ == "__main__":
    main()
