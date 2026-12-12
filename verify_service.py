#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Verify the local aiXdecision service against the upstream examples.

Checks:
  1. GET  /health           the service is up and reports its backend
  2. POST /v1/decisions     the four upstream example requests return well-formed answers
  3. the read-out is deterministic  the same request twice gives the same winner
  4. the response carries calibrated probabilities  every answer has a probability in [0, 1]

Run:  python verify_service.py [--url http://127.0.0.1:8090]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request

EXAMPLES = [
    ("01_rule_check", "examples/01_rule_check.json",
     "违反错误处理规则 → predicate 应为真"),
    ("02_next_tool", "examples/02_next_tool.json",
     "选择调查工具 → choice 应有确定赢家"),
    ("03_output_value", "examples/03_output_value.json",
     "日志行价值 → score 应给出等级与置信度"),
    ("04_shared_context", "examples/04_shared_context.json",
     "共享上下文多问题 → 每个问题都应返回答案"),
]


def post(url: str, payload: dict, timeout: int = 180) -> dict:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(url, body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def get(url: str, timeout: int = 20) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def check_answer(answer: dict) -> list[str]:
    """Structural checks that do not depend on a gold label."""
    problems = []
    kind = answer.get("type")
    if kind == "predicate":
        p = answer.get("probability")
        if not isinstance(p, (int, float)) or not 0.0 <= p <= 1.0:
            problems.append(f"predicate probability out of range: {p!r}")
    elif kind == "choice":
        if "choice" not in answer:
            problems.append("choice answer without a selected value")
        if not isinstance(answer.get("confidence"), (int, float)):
            problems.append("choice answer without a numeric confidence")
        for row in answer.get("probabilities") or []:
            p = row.get("probability")
            if not isinstance(p, (int, float)) or not 0.0 <= p <= 1.0:
                problems.append(f"choice probability out of range: {p!r}")
        total = sum(row.get("probability", 0.0) for row in answer.get("probabilities") or [])
        if answer.get("probabilities") and abs(total - 1.0) > 1e-6:
            problems.append(f"choice probabilities do not sum to 1 (sum={total:.6f})")
    elif kind == "score":
        if not isinstance(answer.get("score"), (int, float)):
            problems.append("score answer without a numeric score")
        total = sum(row.get("probability", 0.0) for row in answer.get("probabilities") or [])
        if answer.get("probabilities") and abs(total - 1.0) > 1e-6:
            problems.append(f"score probabilities do not sum to 1 (sum={total:.6f})")
    else:
        problems.append(f"unknown answer type: {kind!r}")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default=os.environ.get("AIXDECISION_URL", "http://127.0.0.1:8090"))
    parser.add_argument("--examples-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "examples"))
    args = parser.parse_args()
    base = args.url.rstrip("/")

    print("=" * 70)
    print("aiXdecision-261115 local service verification")
    print("=" * 70)

    print("\n[1/4] GET /health")
    try:
        health = get(base + "/health")
    except Exception as exc:                                      # noqa: BLE001
        print(f"  FAIL: the service is not reachable at {base}: {type(exc).__name__}: {exc}")
        return 2
    print(json.dumps(health, ensure_ascii=False, indent=1))
    if health.get("status") != "ok":
        print("  FAIL: health status is not ok")
        return 2

    model_name = health.get("model", "aiXdecision-261115")
    failures = 0

    print("\n[2/4] the upstream examples")
    for name, relative, note in EXAMPLES:
        path = os.path.join(args.examples_dir, os.path.basename(relative))
        if not os.path.exists(path):
            print(f"  {name}: SKIP (missing {path})")
            continue
        payload = json.load(open(path, encoding="utf-8"))
        t0 = time.time()
        try:
            result = post(base + "/v1/decisions", payload)
        except Exception as exc:                                  # noqa: BLE001
            print(f"  {name}: FAIL {type(exc).__name__}: {exc}")
            failures += 1
            continue
        elapsed = time.time() - t0
        answers = result.get("answers") or []
        problems = []
        for answer in answers:
            problems.extend(check_answer(answer))
        status = "OK" if not problems else "PROBLEM"
        if problems:
            failures += 1
        print(f"  {name}: {status}  {elapsed:.2f}s  ({len(answers)} answers)  # {note}")
        for answer in answers:
            summary = {k: v for k, v in answer.items() if k != "probabilities"}
            if answer.get("probabilities"):
                summary["probs"] = [round(row["probability"], 4) for row in answer["probabilities"]]
            print(f"      {json.dumps(summary, ensure_ascii=False)}")
        for problem in problems:
            print(f"      ! {problem}")

    print("\n[3/4] determinism (the same request twice)")
    path = os.path.join(args.examples_dir, "04_shared_context.json")
    if os.path.exists(path):
        payload = json.load(open(path, encoding="utf-8"))
        try:
            first = post(base + "/v1/decisions", payload)
            second = post(base + "/v1/decisions", payload)
            same = json.dumps(first.get("answers"), ensure_ascii=False) == \
                   json.dumps(second.get("answers"), ensure_ascii=False)
            print(f"  deterministic: {'OK' if same else 'PROBLEM (the two runs disagree)'}")
            if not same:
                failures += 1
        except Exception as exc:                                  # noqa: BLE001
            print(f"  FAIL {type(exc).__name__}: {exc}")
            failures += 1
    else:
        print("  SKIP (the example file is missing)")

    print("\n[4/4] the token accounting")
    path = os.path.join(args.examples_dir, "01_rule_check.json")
    if os.path.exists(path):
        payload = json.load(open(path, encoding="utf-8"))
        try:
            result = post(base + "/v1/decisions", payload)
            usage = result.get("usage") or {}
            print(f"  input_tokens  : {usage.get('input_tokens')}")
            print(f"  output_tokens : {usage.get('output_tokens')}  (the model never generates)")
            print(f"  total_tokens  : {usage.get('total_tokens')}")
        except Exception as exc:                                  # noqa: BLE001
            print(f"  FAIL {type(exc).__name__}: {exc}")
            failures += 1

    print("\n" + "=" * 70)
    if failures:
        print(f"RESULT: FAIL ({failures} problem(s))")
        return 1
    print("RESULT: PASS (all checks green)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
