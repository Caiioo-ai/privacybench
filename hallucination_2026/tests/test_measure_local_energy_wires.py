"""
The energy probe measures a build through the engine that serves it. An OpenAI-compatible server
(mlx_lm.server, llama.cpp, LM Studio) reports its token count in `usage.completion_tokens`, not in
Ollama's `eval_count`; reading the wrong field would divide the energy by zero tokens, or by none
at all, and the calibration would silently hold no figure for the build.
"""
from __future__ import annotations

import json
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import measure_local_energy  # noqa: E402


class _OpenAIStub(BaseHTTPRequestHandler):
    requests: list = []
    completion_tokens = 200

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).requests.append((self.path, body))
        if self.path != "/v1/chat/completions":
            self.send_response(404)
            self.end_headers()
            return
        usage = {"prompt_tokens": 30}
        if type(self).completion_tokens is not None:
            usage["completion_tokens"] = type(self).completion_tokens
        payload = json.dumps({"choices": [{"message": {"role": "assistant", "content": "text"}}], "usage": usage}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


class TestOpenAIWire(unittest.TestCase):
    def setUp(self):
        _OpenAIStub.requests = []
        _OpenAIStub.completion_tokens = 200
        self.server = HTTPServer(("127.0.0.1", 0), _OpenAIStub)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.endpoint = f"http://127.0.0.1:{self.server.server_address[1]}/v1"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def probe(self):
        return measure_local_energy.probe_model_energy(
            self.endpoint, "mlx-community/some-build-4bit", "unused", idle_watts=10.0, wire="openai-chat", reader=lambda: 50.0,
        )

    def test_tokens_come_from_usage_and_energy_is_divided_by_them(self):
        res = self.probe()
        self.assertNotIn("error", res)
        self.assertEqual(res["model"], "mlx-community/some-build-4bit")
        self.assertEqual(res["total_tokens_sampled"], 200 * len(measure_local_energy.CALIBRATION_PROMPTS))
        for run in res["runs"]:
            self.assertEqual(run["completion_tokens"], 200)
            # A steady 50 W against a 10 W idle is 40 W above idle for the length of the call.
            self.assertAlmostEqual(run["marginal_joules_per_token"], 40.0 * run["wall_seconds"] / 200, delta=0.002)
        # Every request went to the OpenAI route with the build's name; nothing was sent to an Ollama route.
        self.assertTrue(_OpenAIStub.requests)
        self.assertEqual({path for path, _ in _OpenAIStub.requests}, {"/v1/chat/completions"})
        self.assertEqual({body["model"] for _, body in _OpenAIStub.requests}, {"mlx-community/some-build-4bit"})

    def test_a_server_that_reports_no_token_count_gives_no_figure(self):
        _OpenAIStub.completion_tokens = None
        res = self.probe()
        self.assertIn("error", res)
        self.assertNotIn("marginal_joules_per_token", res)


if __name__ == "__main__":
    unittest.main()
