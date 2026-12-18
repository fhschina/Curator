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

"""Columns shared by the pair builder and judge."""

PAIR_COLUMNS = [
    "pair_type",
    "expected_duplicate",
    "group_id_a",
    "group_id_b",
    "id_a",
    "id_b",
    "doc_id_a",
    "doc_id_b",
    "text_a",
    "text_b",
    "pair_id",
]
