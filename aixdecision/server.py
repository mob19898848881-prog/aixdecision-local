# SPDX-License-Identifier: Apache-2.0
"""Luna Decisions text endpoint for aiXdecision."""

import argparse
import hmac
import logging
import os
import traceback
from pathlib import Path

from aiohttp import web
from pydantic import ValidationError

from .decision import ContextLengthError, DecisionService, EvidenceInputError
from .model import load_profile
from .schema import DecisionRequest


LOG = logging.getLogger(__name__)
SERVICE = web.AppKey("service", DecisionService)
STATUS = web.AppKey("status", dict)


def _error(status: int, message: str, code: str, param: str | None = None) -> web.Response:
    kind = {401: "authentication_error", 503: "server_error"}.get(status, "invalid_request_error")
    return web.json_response({"error": {"message": message, "type": kind, "code": code, "param": param}}, status=status)


def create_app(profile, tokenizer, backend, max_model_len: int, api_key: str | None = None) -> web.Application:
    if api_key is not None and not api_key.strip():
        raise ValueError("AIXDECISION_API_KEY must not be empty when set")
    app = web.Application(client_max_size=64 * 1024**2)

    async def lifespan(application):
        service = DecisionService(profile, tokenizer, backend, max_model_len, backend.parallel_scores)
        try:
            report = await backend.start()
            application[SERVICE] = service
            application[STATUS] = {
                "status": "ok", "model": profile.name, "backend": backend.name,
                "max_prompt_tokens": max_model_len - 1, "prompt_attention": "bidirectional",
                "weight_sha256_verified": profile.weight_sha256_verified,
                "auth_required": api_key is not None, **report,
            }
            LOG.info("aiXdecision ready (model=%s, backend=%s, max_model_len=%d, auth_required=%s)",
                     profile.name, backend.name, max_model_len, api_key is not None)
            yield
        finally:
            await backend.close()

    async def health(request):
        try:
            await backend.check_health()
        except Exception:
            return _error(503, "The inference backend is unavailable.", "backend_unavailable")
        return web.json_response(request.app[STATUS])

    async def decisions(request):
        if api_key is not None and not hmac.compare_digest(
            request.headers.get("Authorization", "").encode(),
            f"Bearer {api_key}".encode(),
        ):
            return _error(401, "Invalid bearer credential.", "invalid_api_key")
        try:
            body = DecisionRequest.model_validate_json(await request.read())
        except ValidationError as exc:
            detail = exc.errors(include_url=False, include_input=False, include_context=False)[0]
            param = ".".join(str(part) for part in detail["loc"]) or None
            return _error(400, "Invalid Luna Decisions text request.", detail["type"], param)
        except web.HTTPRequestEntityTooLarge:
            return _error(413, "The request body is too large.", "request_too_large")
        if body.model != profile.name:
            return _error(404, "The requested model is not served here.", "model_not_found", "model")
        try:
            result = await request.app[SERVICE].decide(body)
            return web.json_response(result)
        except ContextLengthError as exc:
            return _error(400, str(exc), "context_length_exceeded", "input")
        except EvidenceInputError:
            return _error(400, "Invalid input data.", "invalid_input", "input")
        except Exception as exc:
            LOG.error("Decision failed (%s)\n%s", type(exc).__name__, "".join(traceback.format_tb(exc.__traceback__)))
            return _error(503, "The inference backend could not complete the request.", "backend_error")

    app.cleanup_ctx.append(lifespan)
    app.router.add_get("/health", health)
    app.router.add_post("/v1/decisions", decisions)
    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("pytorch", "vllm", "llamacpp"), default="pytorch")
    parser.add_argument("--llama-url", default=os.environ.get("AIXDECISION_LLAMA_URL", "http://127.0.0.1:8081"),
                        help="llama-server base URL for the llamacpp backend")
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--max-model-len", type=int, default=65536)
    parser.add_argument("--memory-fraction", type=float)
    parser.add_argument("--verify-weights", action="store_true")
    parser.add_argument("--require-api-key", action="store_true")
    args = parser.parse_args()

    api_key = os.environ.get("AIXDECISION_API_KEY")
    if api_key is not None and not api_key.strip():
        parser.error("AIXDECISION_API_KEY must not be empty when set")
    if args.require_api_key and api_key is None:
        parser.error("--require-api-key requires AIXDECISION_API_KEY to be set")

    if args.backend == "pytorch":
        from .torch_backend import TorchBackend as Backend
    elif args.backend == "llamacpp":
        from .llamacpp_backend import LlamaCppBackend as Backend
    else:
        from .vllm_backend import VLLMBackend as Backend
    profile = load_profile(args.model.resolve(), args.verify_weights)
    if not 128 <= args.max_model_len <= profile.max_positions:
        parser.error(f"--max-model-len must be between 128 and {profile.max_positions}")
    fraction = args.memory_fraction if args.memory_fraction is not None else Backend.default_memory_fraction
    if not 0 < fraction <= 1:
        parser.error("--memory-fraction must be in (0, 1]")

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(profile.path, local_files_only=True)
    if args.backend == "llamacpp":
        backend = Backend(profile, fraction, args.max_model_len, llama_url=args.llama_url)
    else:
        backend = Backend(profile, fraction, args.max_model_len)
    app = create_app(profile, tokenizer, backend, args.max_model_len, api_key)
    logging.basicConfig(level=logging.INFO)
    web.run_app(app, host=args.host, port=args.port, access_log=None)


if __name__ == "__main__":
    main()
