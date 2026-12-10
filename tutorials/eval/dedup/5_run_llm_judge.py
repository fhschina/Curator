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

"""Judge both display orders of each Step 3 pair with the selected Curator retention rubric."""

from __future__ import annotations

import argparse
from pathlib import Path

from content_retention.routed import CombineRoutedOrders, PrepareRoutedOrders, judge_column, load_rubrics
from retention import CombineOrders, PrepareOrders

from nemo_curator.backends.ray_data import RayDataExecutor
from nemo_curator.core.client import RayClient
from nemo_curator.eval.llm_judge.workflow import LLMJudgeWorkflow, _start_inference_server, build_pipeline

_DEFAULT_JUDGE_CONFIG = Path(__file__).resolve().parent / "judge_config" / "fuzzy_pair_judge.yaml"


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
        help="YAML file defining the model, Jinja templates, and rubric (default: judge_config/fuzzy_pair_judge.yaml).",
    )
    parser.add_argument(
        "--input-path",
        required=True,
        help="Directory of JSONL document pairs from Step 3 (raw or span-aligned).",
    )
    parser.add_argument("--endpoint", help="Use an existing model endpoint, including /v1.")
    parser.add_argument("--output-path", required=True, help="Directory for judged-pair output partitions.")
    parser.add_argument("--output-format", default="jsonl", choices=("jsonl", "parquet"))
    parser.add_argument(
        "--checkpoint-path",
        default=None,
        help="Optional durable Curator checkpoint directory for this pipeline.",
    )

    return parser.parse_args()


def main() -> None:
    args = _parse_args()

    workflow = LLMJudgeWorkflow(
        judge_config=args.judge_config,
        input_path=args.input_path,
        output_path=args.output_path,
        input_format="jsonl",
        output_format=args.output_format,
        checkpoint_path=args.checkpoint_path,
    )

    retention_judge = workflow.config.get("retention_judge")
    with RayClient(ray_temp_dir=args.ray_temp_dir):
        if retention_judge is None and args.endpoint is None:
            workflow.run()
            return
        server = None
        try:
            endpoint = args.endpoint
            if endpoint is None:
                server = _start_inference_server(
                    workflow.config, workflow.config["models"], config_path=workflow.config_path
                )
                endpoint = server.endpoint
            judge_stages = workflow._build_judge_stages(endpoint=endpoint)
            if retention_judge is not None and "rubric" in workflow.config:
                config = workflow.config
                directory = workflow.config_path.parent
                if len(judge_stages) != 1:
                    msg = "Routed retention requires one execution stage."
                    raise ValueError(msg)
                if guide_path := config.get("excerpt_guide_path"):
                    guide = (directory / guide_path).read_text(encoding="utf-8")
                else:
                    guide = config["excerpt_guide"]
                prepare = PrepareRoutedOrders(
                    rubrics=load_rubrics(config, directory),
                    rubric=config["rubric"],
                    excerpt_guide=guide,
                    seed_namespace=config["seed_namespace"],
                    seed_round=config.get("seed_round", 1),
                    pairs_per_batch=config.get("pairs_per_batch", 16),
                )
                judge_stages[0][1].add_column(judge_column(retention_judge, config["models"][0]["alias"]))
                combine = CombineRoutedOrders(judgment_column=retention_judge)
            elif retention_judge is not None:
                prepare = PrepareOrders()
                combine = CombineOrders(judgment_column=retention_judge)
            pipeline = build_pipeline(
                input_path=workflow.input_path,
                input_format=workflow.input_format,
                output_path=workflow.output_path,
                output_format=workflow.output_format,
                judge_stages=judge_stages,
                language_filter_stage=None,
                files_per_partition=workflow.files_per_partition,
            )
            if retention_judge is not None:
                # The native pipeline starts with a reader and ends with a writer.
                pipeline.stages.insert(1, prepare)
                pipeline.stages.insert(-1, combine)
            pipeline.run(executor=RayDataExecutor(), checkpoint_path=args.checkpoint_path)
        finally:
            if server is not None:
                server.stop()


if __name__ == "__main__":
    main()
