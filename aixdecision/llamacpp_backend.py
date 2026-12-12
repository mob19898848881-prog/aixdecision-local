# SPDX-License-Identifier: Apache-2.0
"""Candidate scores from a llama.cpp GGUF file served by llama-server.

The model is read exactly the way the reference PyTorch backend reads it: one forward pass per rendered prompt,
the read-out position is the last prompt token, and the score of an option is the dot product of the final hidden
state with the output-embedding row of that option's letter token.

llama-server exposes the next-token distribution at that same position through /completion with n_probs set. The
returned log-probabilities are the full-vocabulary softmax of the logits; the letter rows are therefore the logits
up to one additive constant, and softmax over the option letters is invariant to that constant. Dividing the
log-probabilities by the per-type temperature and normalising over the listed options reproduces the reference
computation (this is the same identity the StartLux GGUF deployment relies on).

Nothing is generated: n_predict is 1 and the temperature is set to -1 (greedy, no sampling).
"""
from __future__ import annotations

import asyncio
import json
import os
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor


class LlamaCppBackend:
    """CandidateScorer over a llama.cpp GGUF checkpoint."""

    name = "llamacpp"
    parallel_scores = 4
    default_memory_fraction = 0.90

    def __init__(self, profile, memory_fraction: float, max_model_len: int, llama_url: str | None = None,
                 workers: int = 4, timeout: int = 900):
        self.profile = profile
        self.memory_fraction = memory_fraction
        self.max_model_len = max_model_len
        self.url = (llama_url or os.environ.get("AIXDECISION_LLAMA_URL", "http://127.0.0.1:8081")).rstrip("/")
        self.timeout = timeout
        self.pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="decision-llamacpp")
        # The letter tokens are contiguous; the tokenizer check in DecisionService confirms they are A-Z.
        self.letter_ids = list(self.profile.letter_ids)

    async def start(self) -> dict:
        return await asyncio.get_running_loop().run_in_executor(self.pool, self._start)

    def _start(self) -> dict:
        try:
            with urllib.request.urlopen(self.url + "/health", timeout=15) as response:
                health = json.loads(response.read())
        except Exception as exc:                                  # noqa: BLE001 - surfaced as a startup error
            raise RuntimeError(f"llama-server is not reachable at {self.url}: {exc}") from exc
        return {"backend": "llama.cpp", "llama_url": self.url, "llama_health": health}

    async def score_candidates(self, token_ids: list[int], candidate_ids: tuple[int, ...]) -> list[float]:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self.pool, self._score, token_ids, candidate_ids)

    def _score(self, token_ids: list[int], candidate_ids: tuple[int, ...]) -> list[float]:
        # n_probs asks for the whole vocabulary so that every option letter is present in the answer.
        # post_sampling_probs=false (the server default) returns the pre-sampling softmax of the raw
        # logits, which is the distribution the reference PyTorch backend reads; the post-sampling
        # distribution would already have been distorted by the sampler.
        body = json.dumps({
            "prompt": token_ids,
            "n_predict": 1,
            "temperature": -1,
            "n_probs": 4096,
            "post_sampling_probs": False,
            "cache_prompt": False,
        }).encode()
        request = urllib.request.Request(self.url + "/completion", body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            out = json.loads(response.read())
        rows = out.get("completion_probabilities") or out.get("probs")
        if not rows:
            raise RuntimeError("llama-server returned no completion probabilities")
        logprobs = {entry["id"]: entry["logprob"] for entry in rows[0]["top_logprobs"]}
        missing = [token for token in candidate_ids if token not in logprobs]
        if missing:
            raise RuntimeError(f"llama-server did not return the option letters {missing}")
        return [logprobs[token] for token in candidate_ids]

    async def check_health(self) -> None:
        with urllib.request.urlopen(self.url + "/health", timeout=15):
            return

    async def close(self) -> None:
        self.pool.shutdown(wait=True, cancel_futures=True)
