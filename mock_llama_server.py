#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""A stand-in for llama-server, used to exercise the decision service without the weights.

It answers /health and /completion the way llama-server does for a decision read-out: the top_logprobs of the
next token at the last prompt position, with the option letters ranked among them. The ranking is derived from the
prompt text so that the same prompt always gives the same answer.

Run:  python mock_llama_server.py --port 8081
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LETTERS = list(range(32, 58))          # A-Z


def _letter_rank(prompt_text: str) -> list[int]:
    """A deterministic but prompt-dependent ordering of the option letters."""
    digest = hashlib.sha256(prompt_text.encode("utf-8", "replace")).digest()
    scores = []
    for index, token in enumerate(LETTERS):
        base = digest[index % len(digest)] / 255.0
        # the first option tends to win, the rest fall off
        scores.append(base * 3.0 - index * 0.35)
    order = sorted(range(len(LETTERS)), key=lambda i: -scores[i])
    return order


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, code: int, payload: dict):
        data = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path.startswith("/health"):
            self._send(200, {"status": "ok", "model": "mock"})
        elif self.path.startswith("/props"):
            self._send(200, {"mock": True})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        try:
            payload = json.loads(self.rfile.read(length) or b"{}")
        except ValueError:
            self._send(400, {"error": "bad json"})
            return
        if not self.path.startswith("/completion"):
            self._send(404, {"error": "not found"})
            return

        prompt = payload.get("prompt", "")
        if isinstance(prompt, list):
            prompt_text = " ".join(str(t) for t in prompt)
        else:
            prompt_text = str(prompt)
        n_probs = int(payload.get("n_probs", 20) or 20)

        order = _letter_rank(prompt_text)
        # softmax over the letters with a fixed spread
        raw = [4.0 - 0.6 * rank for rank in range(len(LETTERS))]
        maximum = max(raw)
        weights = [math.exp(value - maximum) for value in raw]
        total = sum(weights)
        probs = [w / total for w in weights]

        top = []
        for index in order[:min(n_probs, len(LETTERS))]:
            token = LETTERS[index]
            top.append({"id": token, "token": chr(ord("A") + index), "logprob": math.log(probs[index])})
        # pad the list so the response looks like the real one
        for extra in range(len(top), min(n_probs, 64)):
            top.append({"id": 1000 + extra, "token": f"x{extra}", "logprob": -12.0 - extra * 0.01})

        self._send(200, {
            "content": "",
            "id": 1,
            "model": "mock",
            "stop": True,
            "completion_probabilities": [{"prob": 1.0, "token": top[0]["token"], "top_logprobs": top,
                                          "bytes": [0], "id": top[0]["id"]}],
            "timings": {"prompt_ms": 1.0, "prompt_per_second": 1.0, "predicted_ms": 1.0,
                        "predicted_per_second": 1.0, "predicted_n": 1},
        })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8081)
    args = parser.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"mock llama-server on http://127.0.0.1:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
