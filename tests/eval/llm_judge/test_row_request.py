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

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pandas as pd
import pytest

from nemo_curator.tasks import DocumentBatch

if TYPE_CHECKING:
    from pathlib import Path

    from pytest_httpserver import HTTPServer

pytest.importorskip("data_designer.config")
from nemo_curator.eval.llm_judge.workflow import build_config_builder
from nemo_curator.stages.synthetic.nemo_data_designer import DataDesignerStage


def test_configured_judge_sends_each_rows_schema_and_seed(httpserver: HTTPServer, tmp_path: Path) -> None:
    requests = [
        {
            "messages": [{"role": "user", "content": span}],
            "seed": seed,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "citation", "schema": {"type": "string", "enum": [span]}},
            },
        }
        for seed, span in [(123, "A1"), (456, "B2")]
    ]
    model = "test-judge"
    for request in requests:
        message = request["messages"][0]
        wire_message = {**message, "content": [{"type": "text", "text": message["content"]}]}
        httpserver.expect_oneshot_request(
            "/v1/chat/completions",
            method="POST",
            json={"model": model, **request, "messages": [wire_message]},
        ).respond_with_json(
            {
                "id": "test",
                "object": "chat.completion",
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": "accepted"}, "finish_reason": "stop"}
                ],
            }
        )
    builder, providers = build_config_builder(
        tmp_path / "judge.yaml",
        endpoint=httpserver.url_for("/v1"),
        models=[{"alias": "configured", "model": model}],
        judges=[{"name": "answer", "request_column": "per_order", "model_alias": "configured"}],
    )
    stage = DataDesignerStage(config_builder=builder, model_providers=providers)
    output = stage.process(
        DocumentBatch(dataset_name="probe", data=pd.DataFrame({"per_order": [json.dumps(r) for r in requests]}))
    )
    httpserver.check_assertions()
    assert [answer["content"] for answer in output.to_pandas()["answer"]] == ["accepted", "accepted"]
