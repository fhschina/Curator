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
from contextlib import ExitStack
from pathlib import Path
from tempfile import gettempdir

from content_retention.routed import CombineRoutedOrders, PrepareRoutedOrders, judge_column, load_rubrics
from retention import CombineOrders, PairJudgeStage, PrepareOrders

from nemo_curator.backends.ray_data import RayDataExecutor
from nemo_curator.core.client import RayClient
from nemo_curator.core.serve import DynamoServerConfig, DynamoVLLMModelConfig, InferenceServer
from nemo_curator.eval.llm_judge.workflow import LLMJudgeWorkflow, build_config_builder, build_pipeline

_DEFAULT_JUDGE_CONFIG = Path(__file__).resolve().parent / "judge_config" / "fuzzy_pair_judge.yaml"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    parser.add_argument(
        "--ray-temp-dir",
        default=str(Path(gettempdir()) / "ray"),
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
        help="Directory of JSONL document pairs from Step 3.",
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


def model_server(workflow: LLMJudgeWorkflow) -> InferenceServer:
    config = workflow.config
    backend = dict(config.get("dynamo_server", {}))
    env = backend.get("subprocess_env", {})
    if env.get("PYTHONPATH"):
        backend["subprocess_env"] = {
            **env,
            "PYTHONPATH": str((workflow.config_path.parent / env["PYTHONPATH"]).resolve()),
        }
    return InferenceServer(
        models=[
            DynamoVLLMModelConfig(
                model_identifier=model["model"],
                model_name=model.get("served_model_name", model["model"]),
                **model.get("dynamo_model", {}),
            )
            for model in config["models"]
        ],
        backend=DynamoServerConfig(**backend),
        **config.get("inference_server", {}),
    )


def validate_judge_config(config: dict) -> None:
    """Allow native judge stages or one routed stage with a row-specific judge column."""
    stages = config["execution"]["stages"]
    if not stages or not config.get("models"):
        msg = "Judge YAML requires nonempty execution.stages and models."
        raise ValueError(msg)
    for model in config["models"]:
        require_strings(model, ("alias", "model"), "models[]")
    for stage in stages:
        require_strings(stage, ("name",), "execution.stages[]")
    if "rubric" not in config and all(stage["judges"] for stage in stages):
        names = {validate_native_judge(judge) for stage in stages for judge in stage["judges"]}
        if "retention_judge" in config and config["retention_judge"] not in names:
            msg = "retention_judge must name a judge in execution.stages[].judges."
            raise ValueError(msg)
        return
    require_strings(
        config,
        ("retention_judge", "rubric", "seed_namespace", "system_prompt_path", "prompt_path", "response_format_path"),
        "routed judge",
    )
    guide_key = "excerpt_guide_path" if "excerpt_guide_path" in config else "excerpt_guide"
    require_strings(config, (guide_key,), "routed judge")
    if len(stages) != 1 or stages[0]["judges"]:
        msg = "Routed retention expects one execution stage with judges: []."
        raise ValueError(msg)


def require_strings(config: dict, keys: tuple[str, ...], section: str) -> None:
    missing = [key for key in keys if not isinstance(config.get(key), str) or not config[key].strip()]
    if missing:
        msg = f"Judge YAML ({section}) requires nonempty fields: {', '.join(missing)}."
        raise ValueError(msg)


def validate_native_judge(judge: dict) -> str:
    require_strings(judge, ("name", "prompt_path"), "execution.stages[].judges[]")
    for score in judge["scores"]:
        require_strings(score, ("name", "description"), "judge scores[]")
        if "options" not in score:
            msg = f"Judge YAML score {score['name']!r} is missing options."
            raise ValueError(msg)
    return judge["name"]


def _run_pipeline(workflow: LLMJudgeWorkflow, endpoint: str) -> None:
    config = workflow.config
    name = config.get("retention_judge")
    routed = "rubric" in config
    judge_stages = []
    for stage in config["execution"]["stages"]:
        judges = stage["judges"]
        builder, providers = build_config_builder(
            workflow.config_path, endpoint=endpoint, models=config["models"], judges=judges
        )
        if routed:
            builder.add_column(judge_column(name, config["models"][0]["alias"]))
        names = {judge["name"] for judge in judges}
        filters = [*stage.get("filters", []), *(f for f in config.get("filters", []) if f["judge"] in names)]
        judge_stages.append(
            (stage["name"], builder, providers, stage.get("runtime_env"), stage.get("num_workers"), filters)
        )

    pipeline = build_pipeline(
        input_path=workflow.input_path,
        input_format=workflow.input_format,
        output_path=workflow.output_path,
        output_format=workflow.output_format,
        judge_stages=judge_stages,
        language_filter_stage=None,
        files_per_partition=workflow.files_per_partition,
    )
    if name is not None:
        prepare, combine = PrepareOrders(), CombineOrders(judgment_column=name)
        if routed:
            directory = workflow.config_path.parent
            guide = (
                (directory / config["excerpt_guide_path"]).read_text(encoding="utf-8")
                if "excerpt_guide_path" in config
                else config["excerpt_guide"]
            )
            prepare = PrepareRoutedOrders(
                rubrics=load_rubrics(config, directory),
                rubric=config["rubric"],
                excerpt_guide=guide,
                seed_namespace=config["seed_namespace"],
                seed_round=config.get("seed_round", 1),
                pairs_per_batch=config.get("pairs_per_batch", 16),
            )
            combine = CombineRoutedOrders(judgment_column=name)
        pipeline.stages = [
            pipeline.stages[0],
            prepare,
            *(PairJudgeStage.for_stage(stage) for stage in pipeline.stages[1:-1]),
            combine,
            pipeline.stages[-1],
        ]
    pipeline.run(executor=RayDataExecutor(), checkpoint_path=workflow.checkpoint_path)


def run_at_endpoint(workflow: LLMJudgeWorkflow, endpoint: str | None, *, ray_temp_dir: str | None = None) -> None:
    validate_judge_config(workflow.config)
    with ExitStack() as services:
        if ray_temp_dir is not None:
            services.enter_context(RayClient(ray_temp_dir=ray_temp_dir))
        if not endpoint and "retention_judge" not in workflow.config:
            workflow.run()
            return
        _run_pipeline(workflow, endpoint or services.enter_context(model_server(workflow)).endpoint)


def main() -> None:
    args = _parse_args()
    try:
        workflow = LLMJudgeWorkflow(
            judge_config=args.judge_config,
            input_path=args.input_path,
            input_format="jsonl",
            output_path=args.output_path,
            output_format=args.output_format,
            checkpoint_path=args.checkpoint_path,
        )
    except KeyError as exc:
        msg = f"Judge YAML {args.judge_config} is missing a required field: {exc.args[0]}"
        raise ValueError(msg) from exc
    run_at_endpoint(workflow, args.endpoint, ray_temp_dir=args.ray_temp_dir)


if __name__ == "__main__":
    main()
