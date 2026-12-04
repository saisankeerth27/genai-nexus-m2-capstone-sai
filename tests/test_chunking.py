"""Tests for clause-aware chunking and table preservation."""

from __future__ import annotations

from pathlib import Path

import pytest

from helpdesk.chunking import Chunk, chunk_documents
from helpdesk.ingestion import ingest_documents

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "documents"


@pytest.fixture(scope="module")
def chunks() -> list[Chunk]:
    if not DATA_DIR.is_dir():
        pytest.skip("supplied data pack is not present")
    report = ingest_documents(DATA_DIR)
    assert report.errors == []
    return chunk_documents(report.documents)


def test_chunks_have_unique_ids_and_valid_metadata(chunks: list[Chunk]) -> None:
    assert len(chunks) > 40
    assert len({chunk.chunk_id for chunk in chunks}) == len(chunks)
    for chunk in chunks:
        assert chunk.text.strip()
        assert chunk.page >= 1
        assert chunk.page in chunk.pages
        assert chunk.doc.endswith(".pdf")
        assert chunk.doc_date
        assert chunk.effective_from


def test_exact_clause_chunks_are_available(chunks: list[Chunk]) -> None:
    by_clause = {
        (chunk.doc, chunk.clause_id): chunk
        for chunk in chunks
        if chunk.clause_id is not None
    }
    clause_93 = by_clause[("nfit_academic_regulations_r2024.pdf", "9.3")]
    assert clause_93.page == 3
    assert "Second offence" in clause_93.text

    clause_111 = by_clause[("nfit_academic_regulations_r2024.pdf", "11.1")]
    assert clause_111.page == 3
    assert "160" in clause_111.text

    clause_43 = by_clause[("nfit_academic_regulations_r2024.pdf", "4.3")]
    assert clause_43.page == 1
    assert "24" in clause_43.text and "50" in clause_43.text


def test_refund_table_is_kept_whole(chunks: list[Chunk]) -> None:
    tables = [
        chunk
        for chunk in chunks
        if chunk.doc == "nfit_fee_and_refund_policy_2026-27.pdf"
        and chunk.chunk_type == "table"
    ]
    refund = next(chunk for chunk in tables if "withdraw" in chunk.text.lower())
    assert "Before the first day of classes" in refund.text
    assert "In week 3 or week 4 of classes" in refund.text
    assert "50%" in refund.text
    assert "After week 6" in refund.text
    assert "No refund" in refund.text
    assert refund.page == 1


def test_fee_table_is_kept_whole(chunks: list[Chunk]) -> None:
    fee_table = next(
        chunk
        for chunk in chunks
        if chunk.doc == "nfit_fee_and_refund_policy_2026-27.pdf"
        and chunk.chunk_type == "table"
        and "Tuition fee" in chunk.text
    )
    assert "Rs 1,25,000" in fee_table.text
    assert "Examination fee" in fee_table.text
    assert "Caution deposit" in fee_table.text


def test_grade_table_is_kept_whole(chunks: list[Chunk]) -> None:
    grade_table = next(
        chunk
        for chunk in chunks
        if chunk.doc == "nfit_academic_regulations_r2024.pdf"
        and chunk.chunk_type == "table"
    )
    assert "90 to 100" in grade_table.text
    assert "Below 50, or below 24 in the ESE" in grade_table.text
    assert "AB (Absent)" in grade_table.text
    assert grade_table.page == 2


def test_attendance_circular_replacement_metadata(chunks: list[Chunk]) -> None:
    circular = [chunk for chunk in chunks if chunk.doc.startswith("circular_AC-")]
    by_item = {chunk.replacement_item: chunk for chunk in circular}
    assert by_item["1"].replaces == ["3.1"]
    assert by_item["1"].replacement_kind == "full"
    assert "80%" in by_item["1"].text
    assert by_item["2"].replaces == ["3.3"]
    assert "70%" in by_item["2"].text
    assert by_item["3"].replaces == ["3.5"]
    assert by_item["3"].replacement_kind == "partial"


def test_examination_circular_replacement_metadata(chunks: list[Chunk]) -> None:
    circular = [
        chunk
        for chunk in chunks
        if chunk.doc.startswith("circular_EX-")
    ]
    item_five = next(chunk for chunk in circular if chunk.replacement_item == "5")
    assert set(item_five.replaces) == {"7.2", "7.3"}
    assert item_five.replacement_kind == "full"
    assert "Rs 500" in item_five.text
    assert "Rs 1,000" in item_five.text
    assert "7 working days" in item_five.text


def test_circular_dates_are_preserved(chunks: list[Chunk]) -> None:
    ac = next(chunk for chunk in chunks if chunk.doc.startswith("circular_AC-"))
    ex = next(chunk for chunk in chunks if chunk.doc.startswith("circular_EX-"))
    assert ac.doc_date == "2026-06-02"
    assert ac.effective_from == "2026-07-20"
    assert ex.doc_date == "2026-11-10"
    assert ex.effective_from == "2026-11-10"
