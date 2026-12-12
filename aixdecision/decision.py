# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 StartLux Labs
# Modifications Copyright 2026 aiXcoder
# Modified from StartLux-Decision (prompt.py and readout.py) to serve the
# aiXdecision Luna Decisions HTTP request and response schema. See NOTICE.
"""Shared prompt, scoring and response logic for both inference backends."""

import asyncio
import json
import math
import re
import string
from dataclasses import dataclass
from typing import Protocol

from .model import Profile
from .schema import Choice, DecisionRequest, JsonPart, Predicate, Question, Score


SYSTEM = "Apply the criterion to the evidence. Choose exactly one listed option. Answer with its letter only."
THINK_OFF_SUFFIX = "<think>\n\n</think>\n\n"
BARE_OPTION_ID = re.compile(r"^(?:\(?[A-Za-z][\).]?|\(?\d{1,3}[\).]?|option[_ ]?\d{1,3}|opt[_ ]?\d{1,3})$", re.I)
Option = tuple[str, str | None]


class CandidateScorer(Protocol):
    async def score_candidates(self, token_ids: list[int], candidate_ids: tuple[int, ...]) -> list[float]: ...


class ContextLengthError(ValueError):
    pass


class EvidenceInputError(ValueError):
    pass


def _annotate_indices(value):
    if isinstance(value, list):
        entries = [_annotate_indices(item) for item in value]
        if len(entries) < 8:
            return entries
        return [{"_index": index, **(item if isinstance(item, dict) else {"value": item})}
                for index, item in enumerate(entries)]
    if isinstance(value, dict):
        return {key: _annotate_indices(item) for key, item in value.items()}
    return value


def evidence_text(input_value: str | list) -> str:
    if isinstance(input_value, str):
        return input_value
    content = input_value[0].content
    if isinstance(content, str):
        return content
    pieces = []
    for part in content:
        if isinstance(part, JsonPart):
            try:
                rendered = json.dumps(_annotate_indices(part.data), ensure_ascii=False, allow_nan=False) if part.data else ""
            except (ValueError, RecursionError):
                raise EvidenceInputError("Invalid JSON evidence") from None
            pieces.append(rendered)
        else:
            pieces.append(part.text)
    return "\n\n".join(pieces)


def _norm(value: str) -> str:
    return re.sub(r"[\s_\-]+", " ", value).strip().lower()


def _description(value: str | None) -> str | None:
    return (value.strip() or None) if value is not None else None


def _score_description(index: int, label: str, description: str | None) -> str | None:
    label = label.strip()
    desc = _description(description)
    if label in ("", str(index)) or (desc is not None and _norm(label) == _norm(desc)):
        return desc
    return f"{label}: {desc}" if desc else label


def options_for(question: Question) -> tuple[Option, ...]:
    if isinstance(question, Predicate):
        return (("yes", None), ("no", None))
    if isinstance(question, Score):
        return tuple((str(i), _score_description(i, level.label, level.description))
                     for i, level in enumerate(question.levels))
    # Typed values remain distinct in the prompt and on the wire, including true and "true".
    quote = any(not isinstance(item.value, str) or not item.value.strip()
                or "\n" in item.value or "\r" in item.value for item in question.choices)
    return tuple((json.dumps(item.value, ensure_ascii=False) if quote else item.value, _description(item.description))
                 for item in question.choices)


def render_prompt(tokenizer, evidence: str, instructions: str, kind: str, options: tuple[Option, ...]) -> str:
    hide = kind == "choice" and all(BARE_OPTION_ID.fullmatch(name) and desc for name, desc in options)
    lines = []
    for letter, (name, description) in zip(string.ascii_uppercase, options):
        if hide:
            body = description
        elif description is None or _norm(description) == _norm(name):
            body = name
        else:
            body = f"{name}: {description}"
        lines.append(f"{letter}) {body}")
    text = ("Evidence:\n" + (evidence if evidence.strip() else "(none)") + "\n\nQuestion: "
            + instructions.strip() + "\nOptions:\n" + "\n".join(lines))
    return tokenizer.apply_chat_template(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )


def check_tokenizer(tokenizer, expected_ids: tuple[int, ...]) -> None:
    probe = render_prompt(tokenizer, "s", "q", "predicate", (("yes", None), ("no", None)))
    if not probe.endswith(THINK_OFF_SUFFIX) or len(set(expected_ids)) != 26:
        raise ValueError("Unexpected readout boundary or option tokens")
    prefix = tokenizer.encode(probe, add_special_tokens=False)
    for letter, token in zip(string.ascii_uppercase, expected_ids, strict=True):
        if tokenizer.encode(letter, add_special_tokens=False) != [token]:
            raise ValueError(f"Unexpected token ID for {letter}")
        if tokenizer.encode(probe + letter, add_special_tokens=False) != prefix + [token]:
            raise ValueError(f"{letter} does not tokenize separately at the readout boundary")


def probabilities(scores: list[float], temperature: float) -> list[float]:
    maximum = max(scores)
    weights = [math.exp((score - maximum) / temperature) for score in scores]
    total = sum(weights)
    return [weight / total for weight in weights]


def _groups(count: int, group_size: int) -> list[list[int]]:
    groups = (count + group_size - 1) // group_size
    size, extra = divmod(count, groups)
    start = 0
    parts = []
    for index in range(groups):
        end = start + size + (index < extra)
        parts.append(list(range(start, end)))
        start = end
    return parts


def _combine(first: dict[int, float], final: dict[int, float], residual: float) -> dict[int, float]:
    rest = [index for index in first if index not in final]
    mass = sum(first[index] for index in rest) or 1.0
    merged = {index: prob * (1 - residual) for index, prob in final.items()}
    merged.update({index: residual * first[index] / mass for index in rest})
    total = sum(merged.values())
    return {index: prob / total for index, prob in merged.items()}


def format_answer(question: Question, dist: dict[int, float]) -> dict:
    header = {"type": question.type, "name": question.name}
    if isinstance(question, Predicate):
        return {**header, "probability": dist[0]}
    count = len(dist)
    winner = max(dist, key=dist.__getitem__)
    if isinstance(question, Choice):
        confidence = min(1.0, max(0.0, (count * dist[winner] - 1) / (count - 1)))
        return {**header, "choice": question.choices[winner].value, "confidence": confidence,
                "probabilities": [{"value": item.value, "probability": dist[i]}
                                  for i, item in enumerate(question.choices)]}
    spread = sum(prob * abs(i - winner) for i, prob in dist.items())
    even = sum(abs(i - (count - 1) / 2) for i in range(count)) / count
    return {**header, "score": sum(i * prob for i, prob in dist.items()),
            "confidence": max(0.0, 1 - spread / even),
            "probabilities": [{"value": i, "label": level.label, "probability": dist[i]}
                              for i, level in enumerate(question.levels)]}


@dataclass(frozen=True)
class QuestionPlan:
    question: Question
    options: tuple[Option, ...]
    groups: list[list[int]]
    token_batches: list[list[int]]


async def _collect(coroutines):
    tasks = [asyncio.create_task(coroutine) for coroutine in coroutines]
    try:
        return await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


class DecisionService:
    def __init__(self, profile: Profile, tokenizer, backend: CandidateScorer, max_model_len: int, parallel_scores: int):
        self.profile = profile
        self.tokenizer = tokenizer
        self.backend = backend
        self.max_model_len = max_model_len
        self.slots = asyncio.Semaphore(parallel_scores)
        check_tokenizer(tokenizer, profile.letter_ids)

    def render_ids(self, evidence: str, question: Question, options: tuple[Option, ...]) -> list[int]:
        prompt = render_prompt(self.tokenizer, evidence, question.instructions, question.type, options)
        token_ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        if len(token_ids) >= self.max_model_len:
            raise ContextLengthError(f"Rendered input has {len(token_ids)} tokens. The limit is {self.max_model_len - 1}.")
        return token_ids

    def prepare_question(self, evidence: str, question: Question) -> QuestionPlan:
        options = options_for(question)
        count = len(options)
        groups = ([list(range(count))] if count <= len(self.profile.letter_ids)
                  else _groups(count, self.profile.group_size))
        batches = [self.render_ids(evidence, question, tuple(options[i] for i in group)) for group in groups]
        return QuestionPlan(question, options, groups, batches)

    async def _read(self, ids: list[int], options: list[int], kind: str) -> dict[int, float]:
        async with self.slots:
            scores = await self.backend.score_candidates(ids, self.profile.letter_ids[:len(options)])
        if len(scores) != len(options) or not all(math.isfinite(value) for value in scores):
            raise RuntimeError("The inference backend returned incomplete or non-finite candidate scores")
        return dict(zip(options, probabilities(scores, self.profile.temperatures[kind]), strict=True))

    async def _answer(self, evidence: str, plan: QuestionPlan) -> tuple[dict, int]:
        kind = plan.question.type
        tokens = sum(map(len, plan.token_batches))
        if len(plan.groups) == 1:
            dist = await self._read(plan.token_batches[0], plan.groups[0], kind)
            return format_answer(plan.question, dist), tokens

        reads = await _collect(self._read(ids, group, kind)
                               for ids, group in zip(plan.token_batches, plan.groups, strict=True))
        first = {index: prob for read in reads for index, prob in read.items()}
        finalists = [index for read in reads for index in
                     sorted(read, key=lambda index: -read[index])[:self.profile.finalists_per_group]]
        if len(finalists) > len(self.profile.letter_ids):
            finalists = sorted(finalists, key=lambda index: -first[index])[:len(self.profile.letter_ids)]
        final_ids = self.render_ids(evidence, plan.question, tuple(plan.options[i] for i in finalists))
        final = await self._read(final_ids, finalists, kind)
        dist = _combine(first, final, self.profile.residual)
        return format_answer(plan.question, dist), tokens + len(final_ids)

    async def decide(self, request: DecisionRequest) -> dict:
        evidence = evidence_text(request.input)
        plans = [self.prepare_question(evidence, question) for question in request.questions]
        outputs = await _collect(self._answer(evidence, plan) for plan in plans)
        tokens = sum(count for _, count in outputs)
        return {
            "model": self.profile.name,
            "answers": [answer for answer, _ in outputs],
            "usage": {"input_tokens": tokens, "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
                      "output_tokens": 0, "output_tokens_details": {"reasoning_tokens": 0}, "total_tokens": tokens},
        }
