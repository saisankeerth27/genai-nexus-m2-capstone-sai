"""PDF ingestion for the Campus Student Help Desk.

The ingestion layer is deliberately the only place that talks to PyMuPDF.  It
turns each supplied PDF into a :class:`DocumentText` containing one
:class:`PageText` per PDF page, preserving the original file name and the
human-readable page number (1-based).  No document text is copied into Python
source: everything is extracted at runtime from ``data/documents``.
"""

from __future__ import annotations

import logging
import re
from datetime import date
from pathlib import Path
from typing import Literal

import pymupdf
from pydantic import BaseModel, ConfigDict, Field

LOGGER = logging.getLogger(__name__)

MONTHS = {
    "january": 1,
    "february": 2,
    "march": 3,
    "april": 4,
    "may": 5,
    "june": 6,
    "july": 7,
    "august": 8,
    "september": 9,
    "october": 10,
    "november": 11,
    "december": 12,
}

_DATE_PATTERN = re.compile(
    r"(?P<day>\d{1,2})\s+"
    r"(?P<month>January|February|March|April|May|June|July|August|September|"
    r"October|November|December)\s+"
    r"(?P<year>\d{4})",
    re.IGNORECASE,
)
_ACADEMIC_YEAR_PATTERN = re.compile(r"\b(20\d{2})[-–](20\d{2}|\d{2})\b")
_CLAUSE_PATTERN = re.compile(r"\bclauses?\s+\d+(?:\.\d+)?", re.IGNORECASE)


class IngestionError(RuntimeError):
    """Raised when a single PDF cannot be ingested."""


class PageText(BaseModel):
    """Text extracted from one PDF page."""

    model_config = ConfigDict(frozen=True)

    page: int = Field(ge=1, description="Human-readable PDF page number, starting at 1")
    text: str
    char_count: int = Field(ge=0)
    is_empty: bool


class DocumentText(BaseModel):
    """A supplied document with page-aware text and provenance metadata."""

    model_config = ConfigDict(frozen=True)

    doc: str = Field(description="Original PDF file name, e.g. policy.pdf")
    title: str
    author: str = ""
    doc_type: Literal["regulation", "policy", "circular", "unknown"] = "unknown"
    date: str | None = Field(default=None, description="Document issue/approval date (ISO)")
    date_raw: str | None = None
    effective_from: str | None = Field(
        default=None, description="First date the document's rules apply (ISO)"
    )
    pages: list[PageText]
    empty_pages: list[int] = Field(default_factory=list)
    metadata: dict[str, str] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)

    @property
    def full_text(self) -> str:
        """All page text joined in page order (useful for metadata extraction)."""

        return "\n".join(page.text for page in self.pages)

    @property
    def page_count(self) -> int:
        return len(self.pages)


class IngestionReport(BaseModel):
    """Result of ingesting a directory, including per-file failures."""

    documents: list[DocumentText] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


def _normalise_text(text: str) -> str:
    """Normalise line endings and trailing whitespace without losing layout."""

    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip() for line in text.split("\n")]
    # Collapse runs of more than two blank lines while keeping paragraph breaks.
    cleaned: list[str] = []
    blank_run = 0
    for line in lines:
        if line.strip():
            blank_run = 0
            cleaned.append(line)
        else:
            blank_run += 1
            if blank_run <= 2:
                cleaned.append("")
    return "\n".join(cleaned).strip("\n")


def _parse_long_date(value: str) -> str | None:
    match = _DATE_PATTERN.search(value)
    if not match:
        return None
    try:
        parsed = date(
            int(match.group("year")),
            MONTHS[match.group("month").lower()],
            int(match.group("day")),
        )
    except (KeyError, ValueError):
        return None
    return parsed.isoformat()


def _extract_document_date(text: str) -> tuple[str | None, str | None]:
    """Find the issue/approval date using explicit document wording first."""

    patterns = (
        r"Date:\s*(?P<date>{date})",
        r"Issued on\s+(?P<date>{date})",
        r"Approved by .*?\bon\s+(?P<date>{date})",
        r"Circular\b[^\n]*?\bdated\s+(?P<date>{date})",
    )
    date_token = (
        r"\d{1,2}\s+(?:January|February|March|April|May|June|July|August|"
        r"September|October|November|December)\s+\d{4}"
    )
    for pattern in patterns:
        match = re.search(pattern.format(date=date_token), text, re.IGNORECASE)
        if match:
            raw = match.group("date")
            parsed = _parse_long_date(raw)
            if parsed:
                return parsed, raw
    # Fallback: the first long-form date anywhere in the document.
    match = _DATE_PATTERN.search(text)
    if match:
        raw = match.group(0)
        return _parse_long_date(raw), raw
    return None, None


def _extract_effective_from(text: str, document_date: str | None) -> str | None:
    """Infer when the rules start applying.

    Explicit "from ... on <date>" wording wins.  Otherwise an academic-year
    reference such as 2026-27 is converted to 1 July of its first year.  If
    neither exists, the issue date is the best available effective date.
    """

    explicit = re.search(
        r"\bfrom\b[^.\n]{0,120}?\bon\s+"
        r"(?P<date>\d{1,2}\s+(?:January|February|March|April|May|June|July|"
        r"August|September|October|November|December)\s+\d{4})",
        text,
        re.IGNORECASE,
    )
    if explicit:
        parsed = _parse_long_date(explicit.group("date"))
        if parsed:
            return parsed

    year_match = _ACADEMIC_YEAR_PATTERN.search(text)
    if year_match:
        start_year = int(year_match.group(1))
        academic_start = date(start_year, 7, 1)
        # A document cannot take effect before it was issued.
        if document_date:
            issued = date.fromisoformat(document_date)
            if academic_start < issued:
                return issued.isoformat()
        return academic_start.isoformat()

    return document_date


def _classify_document(filename: str, title: str, text: str) -> str:
    haystack = f"{filename}\n{title}\n{text[:1500]}".lower()
    if "circular no" in haystack or filename.lower().startswith("circular"):
        return "circular"
    if "academic regulations" in haystack or "regulations for b.tech" in haystack:
        return "regulation"
    if "fee and refund policy" in haystack or "policy, academic year" in haystack:
        return "policy"
    return "unknown"


def _extract_title(metadata_title: str, text: str, filename: str) -> str:
    if metadata_title and metadata_title.strip():
        return metadata_title.strip()
    for line in text.splitlines():
        candidate = line.strip()
        if len(candidate) < 8:
            continue
        lowered = candidate.lower()
        if "regulations" in lowered or "policy" in lowered or "circular" in lowered:
            return candidate
    return Path(filename).stem.replace("_", " ").strip()


def extract_document(path: str | Path) -> DocumentText:
    """Extract one PDF into a validated :class:`DocumentText`.

    Raises:
        IngestionError: if the file is missing, encrypted, or cannot be read.
    """

    pdf_path = Path(path)
    if not pdf_path.is_file():
        raise IngestionError(f"PDF not found: {pdf_path}")

    try:
        document = pymupdf.open(pdf_path)
    except Exception as exc:  # pragma: no cover - PyMuPDF raises several types
        raise IngestionError(f"Could not open {pdf_path.name}: {exc}") from exc

    try:
        if document.needs_pass:
            raise IngestionError(f"PDF is encrypted: {pdf_path.name}")

        metadata = {
            str(key): str(value)
            for key, value in (document.metadata or {}).items()
            if value is not None
        }
        pages: list[PageText] = []
        warnings: list[str] = []
        for index, page in enumerate(document):
            try:
                text = _normalise_text(page.get_text("text"))
            except Exception as exc:  # pragma: no cover - defensive
                text = ""
                warnings.append(f"Page {index + 1} could not be read: {exc}")
            pages.append(
                PageText(
                    page=index + 1,
                    text=text,
                    char_count=len(text),
                    is_empty=not text.strip(),
                )
            )

        if not pages:
            raise IngestionError(f"PDF has no pages: {pdf_path.name}")

        empty_pages = [page.page for page in pages if page.is_empty]
        full_text = "\n".join(page.text for page in pages)
        title = _extract_title(metadata.get("title", ""), full_text, pdf_path.name)
        document_date, date_raw = _extract_document_date(full_text)
        effective_from = _extract_effective_from(full_text, document_date)
        doc_type = _classify_document(pdf_path.name, title, full_text)

        if empty_pages:
            warnings.append(f"Empty or unreadable pages: {empty_pages}")
        if document_date is None:
            warnings.append("No document date could be extracted")
        if not _CLAUSE_PATTERN.search(full_text) and doc_type == "regulation":
            warnings.append("No clause identifiers detected")

        return DocumentText(
            doc=pdf_path.name,
            title=title,
            author=metadata.get("author", ""),
            doc_type=doc_type,  # type: ignore[arg-type]
            date=document_date,
            date_raw=date_raw,
            effective_from=effective_from,
            pages=pages,
            empty_pages=empty_pages,
            metadata=metadata,
            warnings=warnings,
        )
    finally:
        document.close()


def ingest_documents(documents_dir: str | Path) -> IngestionReport:
    """Ingest every PDF in a directory, isolating failures per file."""

    directory = Path(documents_dir)
    report = IngestionReport()
    if not directory.is_dir():
        report.errors.append(f"Documents directory not found: {directory}")
        return report

    pdf_paths = sorted(directory.glob("*.pdf"))
    if not pdf_paths:
        report.errors.append(f"No PDF files found in {directory}")
        return report

    for pdf_path in pdf_paths:
        try:
            document = extract_document(pdf_path)
        except IngestionError as exc:
            LOGGER.error("Ingestion failed for %s: %s", pdf_path.name, exc)
            report.errors.append(str(exc))
            continue
        except Exception as exc:  # pragma: no cover - defensive
            LOGGER.exception("Unexpected ingestion failure for %s", pdf_path.name)
            report.errors.append(f"{pdf_path.name}: {exc}")
            continue
        report.documents.append(document)

    return report
