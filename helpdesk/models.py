"""Shared validated response models for the help desk."""

from __future__ import annotations

from pydantic import BaseModel, Field


class Source(BaseModel):
    """A document citation."""

    doc: str = Field(min_length=1)
    page: int = Field(ge=1)


class GeneratedAnswer(BaseModel):
    """Internal generation result before final citation validation."""

    answer: str
    sources: list[Source] = Field(default_factory=list)
    dont_know: bool = False
    method: str = "extractive"


class HelpDeskResponse(BaseModel):
    """The exact public response contract required by the assignment."""

    answer: str
    sources: list[Source] = Field(default_factory=list)
    dont_know: bool = False
