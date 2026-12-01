# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

from c1.__main__ import _load_pairs, _tasks, replay, run


def test_c1_archives_and_replays_both_directions(tmp_path: Path) -> None:
    text_a = "Adjustable desk."
    text_b = "The handle raises the desk by moving the internal screw."
    input_path = tmp_path / "pairs.jsonl"
    input_path.write_text(json.dumps({"pair_id": "desk", "text_a": text_a, "text_b": text_b}) + "\n")
    output = tmp_path / "out"

    class Judge(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            assert self.path == "/v1/chat/completions"
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            prompt = request["messages"][1]["content"]
            schema = request["response_format"]["json_schema"]["name"]
            if schema == "c1_three_source_proposition_types":
                payload = {"commitment": [], "activity_or_function": [], "content": []}
            else:
                assert schema == "c1_source_evidence"
                side = "a" if f"<document_a>\n{text_b}\n" in prompt else "b"
                payload = {
                    "reason": "One source explains how the desk moves.",
                    "review": False,
                    "evidence_a": [],
                    "evidence_b": [],
                }
                payload[f"evidence_{side}"] = [{"span_id": f"{side.upper()}1", "contribution": text_b}]
            response = {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(payload)}}]}
            serialized = json.dumps(response).encode()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(serialized)))
            self.end_headers()
            self.wfile.write(serialized)

    with ThreadingHTTPServer(("127.0.0.1", 0), Judge) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            assert (
                run(_tasks(_load_pairs(input_path), "test", 1), output, f"http://127.0.0.1:{server.server_port}/v1", 2)
                == 2
            )
        finally:
            server.shutdown()
            worker.join()

    assert replay(_tasks(_load_pairs(input_path), "test", 1), output) == 2
    decisions = [json.loads(line) for line in (output / "decisions.jsonl").read_text().splitlines()]
    assert {row["swapped"] for row in decisions} == {True, False}
    assert len({row["seed"] for row in decisions}) == 1
    assert all(row["valid"] for row in decisions)
    assert all(
        row["effective_canonical"] == {"label": "SUBSET", "a_can_replace_b": "no", "b_can_replace_a": "yes"}
        for row in decisions
    )
