"""Tests for effective-date rule resolution and circular replacement."""

from __future__ import annotations

from pathlib import Path

import pytest

from helpdesk.chunking import chunk_documents
from helpdesk.ingestion import ingest_documents
from helpdesk.retrieval import HybridRetriever, RetrievalConfig
from helpdesk.rule_resolver import RuleResolver, infer_as_of

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "documents"


@pytest.fixture(scope="module")
def chunks():
    if not DATA_DIR.is_dir():
        pytest.skip("supplied data pack is not present")
    return chunk_documents(ingest_documents(DATA_DIR).documents)


@pytest.fixture(scope="module")
def resolver(chunks) -> RuleResolver:
    return RuleResolver(chunks)


def test_all_explicit_replacements_are_discovered(resolver: RuleResolver) -> None:
    targets = {(item["target"], item["kind"]) for item in resolver.replacement_summary()}
    assert targets == {
        ("3.1", "full"),
        ("3.3", "full"),
        ("3.5", "partial"),
        ("7.2", "full"),
        ("7.3", "full"),
    }
    assert resolver.unresolved_conflicts == []


def test_attendance_clause_uses_newer_circular(resolver: RuleResolver) -> None:
    resolved = resolver.resolve_clause("3.1", as_of="2026-12-04")
    assert resolved is not None
    assert resolved.status == "replaced"
    assert "80%" in resolved.text
    assert "75%" in resolved.original_text
    assert resolved.doc == "circular_AC-07-2026_attendance.pdf"
    assert resolved.page == 1
    assert [(source.doc, source.page) for source in resolved.sources] == [
        ("circular_AC-07-2026_attendance.pdf", 1)
    ]


def test_condonation_clause_uses_newer_circular(resolver: RuleResolver) -> None:
    resolved = resolver.resolve_clause("3.3", as_of="2026-12-04")
    assert resolved is not None
    assert "70%" in resolved.text
    assert "5 working days" in resolved.text
    assert "Rs 1,000" in resolved.text
    assert resolved.status == "replaced"


def test_partial_detention_replacement_preserves_remaining_sentence(
    resolver: RuleResolver,
) -> None:
    resolved = resolver.resolve_clause("3.5", as_of="2026-12-04")
    assert resolved is not None
    assert resolved.status == "partial"
    assert "below 70%" in resolved.text
    assert "may not write the end-semester examination" in resolved.text
    assert "DT" in resolved.text
    assert {source.doc for source in resolved.sources} == {
        "circular_AC-07-2026_attendance.pdf",
        "nfit_academic_regulations_r2024.pdf",
    }


def test_examination_circular_replaces_both_result_clauses(
    resolver: RuleResolver,
) -> None:
    for clause_id in ("7.2", "7.3"):
        resolved = resolver.resolve_clause(clause_id, as_of="2026-12-04")
        assert resolved is not None
        assert resolved.status == "replaced"
        assert "7 working days" in resolved.text
        assert "Rs 500" in resolved.text
        assert "Rs 1,000" in resolved.text
        assert resolved.doc == "circular_EX-03-2026_examinations.pdf"
        assert "Controller of Examinations" not in resolved.text


def test_unaffected_clause_remains_original(resolver: RuleResolver) -> None:
    resolved = resolver.resolve_clause("9.3", as_of="2026-12-04")
    assert resolved is not None
    assert resolved.status == "original"
    assert "Second offence" in resolved.text
    assert resolved.doc == "nfit_academic_regulations_r2024.pdf"
    assert resolved.page == 3


def test_effective_dates_control_applicability(resolver: RuleResolver) -> None:
    old_attendance = resolver.resolve_clause("3.1", as_of="2025-01-01")
    assert old_attendance is not None
    assert old_attendance.status == "original"
    assert "75%" in old_attendance.text

    before_exam_circular = resolver.resolve_clause("7.2", as_of="2026-08-01")
    assert before_exam_circular is not None
    assert before_exam_circular.status == "original"
    assert "Rs 300" in before_exam_circular.text

    after_exam_circular = resolver.resolve_clause("7.2", as_of="2026-12-04")
    assert after_exam_circular is not None
    assert "Rs 500" in after_exam_circular.text


def test_resolution_rewrites_retrieved_old_clause(
    chunks, resolver: RuleResolver
) -> None:
    retriever = HybridRetriever(
        chunks, RetrievalConfig(use_semantic=False, top_k=5)
    )
    results = retriever.search("How much does a photocopy of my answer script cost?")
    evidence = resolver.resolve_results(results.results, as_of="2026-12-04")
    assert evidence
    assert evidence[0].is_replacement is True
    assert "Rs 500" in evidence[0].text
    assert "Rs 300" not in evidence[0].text
    assert evidence[0].sources[0].doc == "circular_EX-03-2026_examinations.pdf"


def test_attendance_evidence_has_no_duplicate_old_rule(
    chunks, resolver: RuleResolver
) -> None:
    retriever = HybridRetriever(
        chunks, RetrievalConfig(use_semantic=False, top_k=5)
    )
    results = retriever.search("What is the minimum attendance for the exam?")
    evidence = resolver.resolve_results(results.results, as_of="2026-12-04")
    attendance = [item for item in evidence if item.clause_id == "3.1"]
    assert attendance
    assert "80%" in attendance[0].text
    assert all("75%" not in item.text for item in attendance)


def test_query_date_inference() -> None:
    assert infer_as_of("What was the rule in 2025?") == "2025-12-31"
    assert infer_as_of("What applied in 2024-25?") == "2025-06-30"
    assert infer_as_of("What applied in 2026-27?") == "2027-06-30"
    assert infer_as_of("on 2026-08-01") == "2026-08-01"
