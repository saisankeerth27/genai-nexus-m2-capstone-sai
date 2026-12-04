"""Grounded answer generation with Gemini and a deterministic fallback.

Gemini is the primary generator.  The model is discovered from the configured
API rather than assumed, answers are requested as structured JSON, and every
failure path falls back to the evidence-only composer.  API keys are read from
the environment (``.env``) and are never logged.
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass
from typing import Sequence

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from helpdesk.composer import ExtractiveComposer
from helpdesk.models import GeneratedAnswer, Source
from helpdesk.rule_resolver import ResolvedChunk

LOGGER = logging.getLogger(__name__)

load_dotenv()


class LLMAnswer(BaseModel):
    """Structured output requested from Gemini."""

    answer: str
    sources: list[Source] = Field(default_factory=list)
    dont_know: bool = False


@dataclass(frozen=True)
class GenerationConfig:
    model: str | None = None
    temperature: float = 0.1
    max_output_tokens: int = 1200

    @classmethod
    def from_env(cls) -> "GenerationConfig":
        def _float(name: str, default: float) -> float:
            try:
                return float(os.getenv(name, default))
            except (TypeError, ValueError):
                return default

        def _int(name: str, default: int) -> int:
            try:
                return int(os.getenv(name, default))
            except (TypeError, ValueError):
                return default

        return cls(
            model=os.getenv("GEMINI_MODEL") or None,
            temperature=_float("GEMINI_TEMPERATURE", 0.1),
            max_output_tokens=_int("GEMINI_MAX_OUTPUT_TOKENS", 1200),
        )


def _evidence_block(evidence: Sequence[ResolvedChunk]) -> str:
    blocks: list[str] = []
    for index, chunk in enumerate(evidence, start=1):
        sources = ", ".join(
            f"{source.doc} page {source.page}" for source in chunk.sources
        ) or f"{chunk.doc} page {chunk.page}"
        clause = f" clause {chunk.clause_id}" if chunk.clause_id else ""
        replacement = " (current replacement)" if chunk.is_replacement else ""
        blocks.append(
            f"[E{index}] doc={chunk.doc} page={chunk.page}{clause}{replacement}\n"
            f"sources: {sources}\n"
            f"effective_from: {chunk.effective_from or 'unknown'}\n"
            f"text: {chunk.text}"
        )
    return "\n\n".join(blocks)


def build_prompt(question: str, evidence: Sequence[ResolvedChunk]) -> str:
    return f"""You are the official Campus Student Help Desk for Northfield Institute of Technology (NFIT).

Answer the student's question using ONLY the evidence below. Follow these rules:
1. Do not use outside knowledge, web search, or guesses.
2. If the evidence does not support an answer, set "dont_know" to true and say you do not know.
3. If the question asks you to predict an individual decision or result, or to change a record, decline and set "dont_know" to true. You may briefly state the relevant rule.
4. If a circular replaces an older clause, use the current replacement and its effective date. Do not answer with the superseded value.
5. Perform any arithmetic carefully using values stated in the evidence.
6. Cite only documents and page numbers that appear in the evidence. Never invent a citation.
7. Keep the answer concise, clear, and in plain words.

Return a JSON object with exactly these fields:
{{"answer": "...", "sources": [{{"doc": "...", "page": 1}}], "dont_know": false}}

Question: {question}

Evidence:
{_evidence_block(evidence)}
"""


class GeminiGenerator:
    """Thin, defensive wrapper around the Google Gen AI SDK."""

    def __init__(
        self,
        api_key: str | None = None,
        config: GenerationConfig | None = None,
    ) -> None:
        self.config = config or GenerationConfig.from_env()
        self.api_key = (
            api_key
            or os.getenv("GEMINI_API_KEY")
            or os.getenv("GOOGLE_API_KEY")
        )
        self._client = None
        self._working_model: str | None = None
        self._candidate_cache: list[str] | None = None
        self.available = bool(self.api_key)
        if self.available:
            try:
                from google import genai

                self._client = genai.Client(api_key=self.api_key)
            except Exception as exc:  # pragma: no cover - SDK import/config errors
                LOGGER.warning("Gemini client could not be created: %s", exc)
                self.available = False

    def _candidate_models(self) -> list[str]:
        if self._candidate_cache is not None:
            return self._candidate_cache
        candidates: list[str] = []
        if self.config.model:
            candidates.append(self.config.model)
        if self._client is not None:
            try:
                for model in self._client.models.list():
                    name = str(getattr(model, "name", "")).split("/")[-1]
                    if "gemini" in name.lower() and "embedding" not in name.lower():
                        candidates.append(name)
            except Exception as exc:
                LOGGER.info("Gemini model listing unavailable: %s", exc)
        candidates.extend(
            [
                "gemini-2.5-flash",
                "gemini-2.0-flash",
                "gemini-1.5-flash",
            ]
        )
        seen: set[str] = set()
        self._candidate_cache = [
            name for name in candidates if not (name in seen or seen.add(name))
        ]
        return self._candidate_cache

    @staticmethod
    def _parse_response(response: object) -> LLMAnswer | None:
        parsed = getattr(response, "parsed", None)
        if isinstance(parsed, LLMAnswer):
            return parsed
        if isinstance(parsed, dict):
            try:
                return LLMAnswer.model_validate(parsed)
            except Exception:
                return None
        text = getattr(response, "text", None)
        if not text:
            return None
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", str(text).strip(), flags=re.I)
        try:
            return LLMAnswer.model_validate(json.loads(cleaned))
        except Exception:
            return None

    def generate(
        self, question: str, evidence: Sequence[ResolvedChunk]
    ) -> GeneratedAnswer | None:
        if not self.available or not evidence or self._client is None:
            return None

        from google.genai import types

        prompt = build_prompt(question, evidence)
        for model in self._candidate_models():
            try:
                response = self._client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=self.config.temperature,
                        max_output_tokens=self.config.max_output_tokens,
                        response_mime_type="application/json",
                        response_schema=LLMAnswer,
                    ),
                )
            except Exception as exc:
                LOGGER.warning("Gemini generation failed for model %s: %s", model, exc)
                continue

            answer = self._parse_response(response)
            if answer is None or not answer.answer.strip():
                continue
            self._working_model = model
            return GeneratedAnswer(
                answer=answer.answer.strip(),
                sources=answer.sources,
                dont_know=answer.dont_know,
                method=f"gemini:{model}",
            )
        return None


class AnswerGenerator:
    """Generate with Gemini when possible, otherwise compose from evidence."""

    def __init__(
        self,
        config: GenerationConfig | None = None,
        gemini: GeminiGenerator | None = None,
        composer: ExtractiveComposer | None = None,
    ) -> None:
        self.config = config or GenerationConfig.from_env()
        self.gemini = gemini or GeminiGenerator(config=self.config)
        self.composer = composer or ExtractiveComposer()

    def generate(
        self, question: str, evidence: Sequence[ResolvedChunk]
    ) -> GeneratedAnswer:
        if self.gemini.available:
            generated = self.gemini.generate(question, evidence)
            if generated is not None:
                if not generated.dont_know and generated.sources:
                    return generated
                # Gemini may be overly cautious on an answerable question.
                fallback = self.composer.compose(question, evidence)
                if not fallback.dont_know:
                    return fallback
                return generated
        return self.composer.compose(question, evidence)


def generate_answer(
    question: str, evidence: Sequence[ResolvedChunk]
) -> GeneratedAnswer:
    return AnswerGenerator().generate(question, evidence)
