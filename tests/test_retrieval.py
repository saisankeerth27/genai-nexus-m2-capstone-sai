"""Tests for hybrid retrieval behaviour and metadata preservation."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from helpdesk.chunking import chunk_documents
from helpdesk.ingestion import ingest_documents
from helpdesk.retrieval import (
    HybridRetriever,
    RetrievalConfig,
    extract_clause_reference,
    normalize_query,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "documents"


@pytest.fixture(scope="module")
def retriever() -> HybridRetriever:
    if not DATA_DIR.is_dir():
        pytest.skip("supplied data pack is not present")
    chunks = chunk_documents(ingest_documents(DATA_DIR).documents)
    return HybridRetriever(
        chunks,
        RetrievalConfig(use_semantic=False, top_k=6),
    )


def _clauses(result) -> list[tuple[str, str | None, str | None]]:
    return [
        (item.chunk.doc, item.chunk.clause_id, item.chunk.replacement_item)
        for item in result.results
    ]


def test_exact_clause_query_ranks_requested_clause_first(retriever: HybridRetriever) -> None:
    result = retriever.search("What does clause 9.3 say?")
    assert result.clause_reference == "9.3"
    top = result.results[0]
    assert top.chunk.clause_id == "9.3"
    assert top.chunk.page == 3
    assert top.exact_clause_match is True
    assert "Second offence" in top.chunk.text


def test_attendance_query_finds_replacement_circular(retriever: HybridRetriever) -> None:
    result = retriever.search(
        "What is the minimum attendance I need in a course to write its exam?"
    )
    top_two = result.results[:2]
    assert any(
        item.chunk.doc.startswith("circular_AC-") and "3.1" in item.chunk.replaces
        for item in top_two
    )


def test_photocopy_query_finds_updated_circular(retriever: HybridRetriever) -> None:
    result = retriever.search("How much does a photocopy of my answer script cost?")
    top_three = result.results[:3]
    assert any(
        item.chunk.doc.startswith("circular_EX-") and "7.2" in item.chunk.replaces
        for item in top_three
    )


def test_refund_query_finds_whole_table(retriever: HybridRetriever) -> None:
    result = retriever.search(
        "How much tuition fee will I get back if I withdraw in the third week?"
    )
    top_three = result.results[:3]
    assert any(
        item.chunk.chunk_type == "table"
        and "withdraw" in item.chunk.text.lower()
        and "50%" in item.chunk.text
        for item in top_three
    )


def test_cgpa_conversion_query(retriever: HybridRetriever) -> None:
    result = retriever.search("My CGPA is 8.2. What percentage is that?")
    assert result.results[0].chunk.clause_id == "6.4"
    assert "CGPA" in result.results[0].chunk.text


def test_credits_query(retriever: HybridRetriever) -> None:
    result = retriever.search("How many credits do I need for my B.Tech degree?")
    assert result.results[0].chunk.clause_id == "11.1"


def test_timing_query_finds_session_clause(retriever: HybridRetriever) -> None:
    result = retriever.search("What are the timings of the end-semester exam sessions?")
    assert result.results[0].chunk.replacement_item == "2"
    assert result.results[0].chunk.doc.startswith("circular_EX-")


def test_hall_entry_query_finds_hall_rules(retriever: HybridRetriever) -> None:
    result = retriever.search("What time can I enter the examination hall?")
    assert result.results[0].chunk.replacement_item == "3"
    assert "15 minutes" in result.results[0].chunk.text


def test_re_evaluation_query_finds_updated_circular(retriever: HybridRetriever) -> None:
    result = retriever.search("What is the re-evaluation application deadline?")
    top_three = result.results[:3]
    assert any(
        item.chunk.doc.startswith("circular_EX-") and "7.3" in item.chunk.replaces
        for item in top_three
    )


def test_section_reference_is_detected(retriever: HybridRetriever) -> None:
    result = retriever.search("What does section 3 of the fee policy say?")
    assert result.section_reference == "3"
    assert any(item.chunk.section_id == "3" for item in result.results)


def test_empty_query_returns_no_results(retriever: HybridRetriever) -> None:
    result = retriever.search("   ")
    assert result.results == []


def test_top_k_is_respected(retriever: HybridRetriever) -> None:
    result = retriever.search("attendance examination fee refund", top_k=3)
    assert len(result.results) == 3


def test_results_are_deduplicated(retriever: HybridRetriever) -> None:
    result = retriever.search("attendance condonation detention examination")
    texts = [item.chunk.text.strip().lower() for item in result.results]
    assert len(texts) == len(set(texts))


def test_every_result_preserves_provenance(retriever: HybridRetriever) -> None:
    result = retriever.search("refund fee attendance examination")
    for item in result.results:
        assert item.chunk.doc.endswith(".pdf")
        assert item.chunk.page >= 1
        assert item.chunk.doc_date
        assert item.score >= 0


def test_query_normalisation_expands_vocabulary() -> None:
    normalized = normalize_query("What is the attendance rule for my exam?")
    assert "attendance" in normalized
    assert "examination" in normalized
    assert extract_clause_reference("According to clause 3.1 ...") == "3.1"


def test_config_reads_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HELPDESK_TFIDF_WEIGHT", "0.7")
    monkeypatch.setenv("HELPDESK_SEMANTIC_WEIGHT", "0.3")
    monkeypatch.setenv("HELPDESK_TOP_K", "4")
    monkeypatch.setenv("HELPDESK_USE_SEMANTIC", "false")
    config = RetrievalConfig.from_env()
    assert config.tfidf_weight == 0.7
    assert config.semantic_weight == 0.3
    assert config.top_k == 4
    assert config.use_semantic is False


@pytest.mark.skipif(
    os.getenv("HELPDESK_TEST_SEMANTIC") != "1",
    reason="set HELPDESK_TEST_SEMANTIC=1 to exercise the embedding model",
)
def test_semantic_retrieval_when_model_is_available() -> None:
    chunks = chunk_documents(ingest_documents(DATA_DIR).documents)
    retriever = HybridRetriever(
        chunks,
        RetrievalConfig(use_semantic=True, top_k=4),
    )
    assert retriever.semantic_available is True
    result = retriever.search("What are the end-semester session timings?")
    assert result.semantic_available is True
    assert result.results[0].chunk.replacement_item == "2"
