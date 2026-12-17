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
from nemo_curator.eval.llm_judge.workflow import build_config_builder
from nemo_curator.pipeline import Pipeline
from nemo_curator.stages.synthetic.nemo_data_designer import DataDesignerStage
from nemo_curator.stages.text.io.reader import JsonlReader
from nemo_curator.stages.text.io.writer import JsonlWriter, ParquetWriter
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


def judge_stage(config_path: Path, endpoint: str, config: dict, order: str, system: dict) -> DataDesignerStage:
    """Bind one display order to a Data Designer column with a per-pair schema and seed."""
    model = config["models"][0]
    builder, providers = build_config_builder(config_path, endpoint=endpoint, models=[model], judges=[])
    builder.add_column(judge_column(model["alias"], order, system))
    return DataDesignerStage(
        config_builder=builder,
        model_providers=providers,
        keep_failed_rows=True,
        row_id_column="pair_row_id",
    ).with_(name=f"ndd_{order}", num_workers=config["execution"]["num_workers"])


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
    writer = JsonlWriter if args.output_format == "jsonl" else ParquetWriter

    with RayClient(ray_temp_dir=args.ray_temp_dir), service as server:
        endpoint = args.endpoint or server.endpoint
        pipeline = Pipeline(
            name="content_retention",
            stages=[
                JsonlReader(file_paths=args.input_path, files_per_partition=1),
                AddId(id_field="pair_row_id"),
                # Modify selects the full writer input before either model runs on the batch.
                Modify(modifier_fn=prepare_evidence, input_fields=[PAIR_COLUMNS], output_fields="orders"),
                judge_stage(args.judge_config, endpoint, config, "ab", prompts["system"]),
                judge_stage(args.judge_config, endpoint, config, "ba", prompts["system"]),
                Modify(
                    modifier_fn=reconcile_orders,
                    input_fields=[["text_a", "text_b", "orders", "ab", "ba"]],
                    output_fields="retention_decision",
                ),
                writer(path=args.output_path, fields=[*PAIR_COLUMNS, "retention_decision"]),
            ],
        )
        pipeline.run(executor=RayDataExecutor(), checkpoint_path=args.checkpoint_path)


if __name__ == "__main__":
    main()
