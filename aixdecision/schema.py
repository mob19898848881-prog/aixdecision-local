# SPDX-License-Identifier: Apache-2.0
"""Typed request fields for the Luna Decisions text interface."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, field_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class TextPart(StrictModel):
    type: Literal["input_text"]
    text: str


class JsonPart(StrictModel):
    type: Literal["input_json"]
    data: dict[str, JsonValue] | list[dict[str, JsonValue]]


EvidencePart = Annotated[TextPart | JsonPart, Field(discriminator="type")]


class EvidenceMessage(StrictModel):
    role: Literal["user"]
    type: Literal["message"] = "message"
    content: str | Annotated[list[EvidencePart], Field(min_length=1)]


class QuestionBase(StrictModel):
    name: str | None = None
    instructions: str

    @field_validator("instructions")
    @classmethod
    def nonblank_instructions(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Instructions must contain text")
        return value


class Predicate(QuestionBase):
    type: Literal["predicate"]


class ChoiceItem(StrictModel):
    value: str | bool
    description: str | None = None


class Choice(QuestionBase):
    type: Literal["choice"]
    choices: list[ChoiceItem] = Field(min_length=2, max_length=255)

    @field_validator("choices")
    @classmethod
    def distinct_choices(cls, items: list[ChoiceItem]) -> list[ChoiceItem]:
        if len({item.value for item in items}) != len(items):
            raise ValueError("Choice values must be unique")
        return items


class ScoreLevel(StrictModel):
    label: str
    description: str | None = None


class Score(QuestionBase):
    type: Literal["score"]
    levels: list[ScoreLevel] = Field(min_length=2, max_length=10)


Question = Annotated[Predicate | Choice | Score, Field(discriminator="type")]


class DecisionRequest(StrictModel):
    model: str
    input: str | Annotated[list[EvidenceMessage], Field(min_length=1, max_length=1)]
    questions: list[Question] = Field(min_length=1, max_length=400)

    @field_validator("questions")
    @classmethod
    def distinct_names(cls, questions: list[Question]) -> list[Question]:
        names = [question.name for question in questions if question.name is not None]
        if len(set(names)) != len(names):
            raise ValueError("Question names must be unique when provided")
        return questions
