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

"""A Data Designer judge for OpenAI requests prepared by an upstream stage."""

from __future__ import annotations

import json

import data_designer.config as dd
from data_designer.engine.models.clients.errors import ProviderError
from data_designer.engine.models.utils import ChatMessage


def row_request_judge(name: str, model_alias: str, request_column: str) -> dd.CustomColumnConfig:
    """Read messages, response_format and seed from one JSON request per row.

    A JSON string keeps row-specific schema keys and their order intact through
    tabular backends. The configured model still owns transport and decoding.
    """

    @dd.custom_column_generator(required_columns=[request_column], model_aliases=[model_alias])
    async def complete(row: dict, generator_params: object, models: dict) -> dict:
        del generator_params
        request = json.loads(row[request_column])
        try:
            response = await models[model_alias].acompletion(
                messages=[ChatMessage(**message) for message in request["messages"]],
                response_format=request["response_format"],
                seed=request["seed"],
            )
            choice = response.choices[0]
            answer = {"content": choice.message.content, "finish_reason": choice.finish_reason, "error": None}
        except ProviderError as exc:
            reason = f"http_{exc.status_code}" if exc.status_code is not None else exc.kind.value
            answer = {"error": "request_failure:" + reason, "content": None, "finish_reason": None}
        except (IndexError, KeyError, TypeError, ValueError) as exc:
            answer = {"error": "invalid_response_envelope:" + str(exc), "content": None, "finish_reason": None}
        return {**row, name: answer}

    return dd.CustomColumnConfig(name=name, generator_function=complete)
