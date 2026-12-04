"""Central Campus Student Help Desk pipeline.

``ask(question)`` is the single public entry point.  It validates the
question, retrieves evidence, resolves circular replacements, checks evidence
sufficiency, generates a grounded answer (Gemini or deterministic fallback),
validates citations, and returns the required JSON-compatible structure.
"""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path

from helpdesk.chunking import chunk_documents
from helpdesk.generation import AnswerGenerator, GenerationConfig
from helpdesk.ingestion import DocumentText, ingest_documents
from helpdesk.retrieval import HybridRetriever, RetrievalConfig
from helpdesk.rule_resolver import RuleResolver, infer_as_of
from helpdesk.validation import evidence_sufficient, validate_response

LOGGER = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "documents"


class HelpDeskPipeline:
    """Build the document index once and answer questions against it."""

    def __init__(
        self,
        data_dir: str | Path | None = None,
        retrieval_config: RetrievalConfig | None = None,
        generation_config: GenerationConfig | None = None,
    ) -> None:
        configured = data_dir or os.getenv("HELPDESK_DATA_DIR")
        self.data_dir = Path(configured) if configured else DEFAULT_DATA_DIR
        report = ingest_documents(self.data_dir)
        if report.errors:
            for error in report.errors:
                LOGGER.warning("Ingestion problem: %s", error)
        if not report.documents:
            raise RuntimeError(
                f"No documents could be ingested from {self.data_dir}. "
                "Place the supplied PDF pack in data/documents."
            )

        self.documents: list[DocumentText] = report.documents
        self.chunks = chunk_documents(self.documents)
        if not self.chunks:
            raise RuntimeError("Documents were ingested but no text chunks were produced.")

        self.retrieval_config = retrieval_config or RetrievalConfig.from_env()
        self.retriever = HybridRetriever(self.chunks, config=self.retrieval_config)
        self.resolver = RuleResolver(self.chunks)
        self.generator = AnswerGenerator(
            config=generation_config or GenerationConfig.from_env()
        )

    def ask(self, question: str) -> dict:
        """Answer one question and return the required public structure."""

        cleaned = " ".join(str(question or "").split())
        if not cleaned:
            return {
                "answer": "Please ask a question about NFIT regulations, fees, or examinations.",
                "sources": [],
                "dont_know": True,
            }
        if len(cleaned) > 2000:
            return {
                "answer": "Please ask a shorter question.",
                "sources": [],
                "dont_know": True,
            }

        try:
            as_of = infer_as_of(cleaned)
            retrieval = self.retriever.search(cleaned)
            evidence = self.resolver.resolve_results(
                retrieval.results, as_of=as_of
            )

            sufficient, reason = evidence_sufficient(cleaned, evidence)
            if not sufficient:
                LOGGER.info("Declining question (%s)", reason)
                return {
                    "answer": (
                        "I don't know. The supplied documents do not contain "
                        "enough information to answer that."
                    ),
                    "sources": [],
                    "dont_know": True,
                }

            generated = self.generator.generate(cleaned, evidence)
            validated = validate_response(generated, evidence, cleaned)
            return validated.model_dump()
        except Exception:
            LOGGER.exception("Unexpected pipeline failure")
            return {
                "answer": (
                    "I don't know. I could not answer that from the supplied "
                    "documents right now."
                ),
                "sources": [],
                "dont_know": True,
            }


_PIPELINE: HelpDeskPipeline | None = None
_PIPELINE_LOCK = threading.Lock()


def get_pipeline() -> HelpDeskPipeline:
    global _PIPELINE
    if _PIPELINE is None:
        with _PIPELINE_LOCK:
            if _PIPELINE is None:
                _PIPELINE = HelpDeskPipeline()
    return _PIPELINE


def reset_pipeline() -> None:
    """Clear the cached pipeline (used by tests and long-running tools)."""

    global _PIPELINE
    with _PIPELINE_LOCK:
        _PIPELINE = None


def ask(question: str) -> dict:
    """Public API: answer a student question with document/page citations."""

    return get_pipeline().ask(question)
