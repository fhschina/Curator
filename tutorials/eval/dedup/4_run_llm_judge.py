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
from contextlib import nullcontext
from pathlib import Path

import yaml
from content_retention.judging import judge_column, reconcile_orders
from content_retention.prepare_evidence import load_prompts, prepare_orders
from pair_fields import PAIR_COLUMNS

from nemo_curator.backends.ray_data import RayDataExecutor
from nemo_curator.core.client import RayClient
from nemo_curator.core.constants import DEFAULT_RAY_TEMP_DIR
from nemo_curator.core.serve import DynamoServerConfig, DynamoVLLMModelConfig, InferenceServer
from nemo_curator.eval.llm_judge.workflow import build_config_builder, build_pipeline
from nemo_curator.stages.text.modifiers import Modify
from nemo_curator.stages.text.modules import AddId

CONFIG_DIR = Path(__file__).resolve().parent / "judge_config"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-path", required=True, help="Directory of Step 3 JSONL pairs.")
    parser.add_argument("--output-path", required=True, help="Directory for judged pairs.")
    parser.add_argument("--output-format", default="jsonl", choices=("jsonl", "parquet"))
    parser.add_argument("--endpoint", help="Existing OpenAI-compatible endpoint ending in /v1.")
    parser.add_argument("--judge-config", type=Path, default=CONFIG_DIR / "fuzzy_pair_judge.yaml")
    parser.add_argument("--checkpoint-path", help="Curator checkpoint directory.")
    parser.add_argument("--ray-temp-dir", default=DEFAULT_RAY_TEMP_DIR)
    return parser.parse_args()


def local_server(config: dict) -> InferenceServer:
    """Let Curator serve the same model locally when no endpoint is supplied."""
    model = config["models"][0]
    return InferenceServer(
        models=[
            DynamoVLLMModelConfig(
                model_identifier=model["model"],
                model_name=model.get("served_model_name"),
                **model["dynamo_model"],
            )
        ],
        backend=DynamoServerConfig(**config["dynamo_server"]),
        **config["inference_server"],
    )


def main() -> None:
    args = _parse_args()
    config = yaml.safe_load(args.judge_config.read_text(encoding="utf-8"))
    try:
        namespace = config["seed_namespace"]
        seed_round = config["seed_round"]
    except KeyError as exc:
        msg = f"Missing {exc.args[0]} in {args.judge_config}"
        raise ValueError(msg) from exc
    if isinstance(seed_round, bool) or not isinstance(seed_round, int) or seed_round < 1:
        msg = "seed_round must be a positive integer"
        raise ValueError(msg)
    prompts = load_prompts(args.judge_config.parent)

    def prepare_evidence(**pair: object) -> dict:
        return prepare_orders(pair, prompts, namespace, seed_round)

    service = nullcontext() if args.endpoint else local_server(config)

    with RayClient(ray_temp_dir=args.ray_temp_dir), service as server:
        endpoint = args.endpoint or server.endpoint
        model = config["models"][0]
        num_workers = config["execution"]["num_workers"]
        judge_stages = []
        for order in ("ab", "ba"):
            builder, providers = build_config_builder(args.judge_config, endpoint=endpoint, models=[model], judges=[])
            builder.add_column(judge_column(model["alias"], order, prompts["system"]))
            # Each display uses the default runtime environment and has no score filters.
            judge_stages.append((order, builder, providers, None, num_workers, []))

        pipeline = build_pipeline(
            input_path=args.input_path,
            input_format="jsonl",
            output_path=args.output_path,
            output_format=args.output_format,
            output_fields=[*PAIR_COLUMNS, "retention_decision"],
            files_per_partition=1,
            language_filter_stage=None,
            keep_failed_rows=True,
            row_id_column="pair_row_id",
            preprocessing_stages=[
                AddId(id_field="pair_row_id"),
                Modify(modifier_fn=prepare_evidence, input_fields=[PAIR_COLUMNS], output_fields="orders"),
            ],
            judge_stages=judge_stages,
            postprocessing_stages=[
                Modify(
                    modifier_fn=reconcile_orders,
                    input_fields=[["text_a", "text_b", "orders", "ab", "ba"]],
                    output_fields="retention_decision",
                ),
            ],
        )
        pipeline.run(executor=RayDataExecutor(), checkpoint_path=args.checkpoint_path)


if __name__ == "__main__":
    main()
