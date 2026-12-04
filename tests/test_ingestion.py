"""Tests for page-aware PDF ingestion."""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest

from helpdesk.ingestion import (
    DocumentText,
    IngestionError,
    extract_document,
    ingest_documents,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "documents"

EXPECTED = {
    "nfit_academic_regulations_r2024.pdf": {
        "pages": 3,
        "type": "regulation",
        "date": "2024-05-14",
        "effective_from": "2024-07-01",
    },
    "nfit_fee_and_refund_policy_2026-27.pdf": {
        "pages": 1,
        "type": "policy",
        "date": "2026-04-01",
        "effective_from": "2026-07-01",
    },
    "circular_AC-07-2026_attendance.pdf": {
        "pages": 1,
        "type": "circular",
        "date": "2026-06-02",
        "effective_from": "2026-07-20",
    },
    "circular_EX-03-2026_examinations.pdf": {
        "pages": 1,
        "type": "circular",
        "date": "2026-11-10",
        "effective_from": "2026-11-10",
    },
}


@pytest.mark.skipif(not DATA_DIR.is_dir(), reason="supplied data pack is not present")
def test_ingests_all_supplied_documents() -> None:
    report = ingest_documents(DATA_DIR)
    assert report.errors == []
    assert len(report.documents) == 4
    assert {document.doc for document in report.documents} == set(EXPECTED)


@pytest.mark.skipif(not DATA_DIR.is_dir(), reason="supplied data pack is not present")
@pytest.mark.parametrize("filename, expected", EXPECTED.items())
def test_document_metadata_and_pages(filename: str, expected: dict) -> None:
    document = extract_document(DATA_DIR / filename)
    assert isinstance(document, DocumentText)
    assert document.page_count == expected["pages"]
    assert document.doc_type == expected["type"]
    assert document.date == expected["date"]
    assert document.effective_from == expected["effective_from"]
    assert document.title
    assert document.empty_pages == []
    assert [page.page for page in document.pages] == list(
        range(1, expected["pages"] + 1)
    )
    for page in document.pages:
        assert page.char_count > 0
        assert page.is_empty is False


@pytest.mark.skipif(not DATA_DIR.is_dir(), reason="supplied data pack is not present")
def test_clause_text_is_extracted_without_manual_copying() -> None:
    document = extract_document(DATA_DIR / "nfit_academic_regulations_r2024.pdf")
    full_text = document.full_text
    assert "3.1" in full_text
    assert "11.1" in full_text
    # Page 3 must be the page carrying clause 11.1.
    page_three = next(page for page in document.pages if page.page == 3)
    assert "11.1" in page_three.text


def test_empty_pages_are_reported(tmp_path: Path) -> None:
    pdf_path = tmp_path / "synthetic.pdf"
    pdf = pymupdf.open()
    pdf.new_page()
    page = pdf.new_page()
    page.insert_text((72, 72), "Clause 1.1 Synthetic content for testing.")
    pdf.save(pdf_path)
    pdf.close()

    document = extract_document(pdf_path)
    assert document.page_count == 2
    assert document.empty_pages == [1]
    assert document.pages[0].is_empty is True
    assert document.pages[1].is_empty is False


def test_missing_pdf_raises_ingestion_error(tmp_path: Path) -> None:
    with pytest.raises(IngestionError):
        extract_document(tmp_path / "missing.pdf")


def test_missing_directory_is_reported(tmp_path: Path) -> None:
    report = ingest_documents(tmp_path / "does-not-exist")
    assert report.documents == []
    assert len(report.errors) == 1
