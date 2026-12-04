"""Clause-aware chunking with table and circular preservation.

The chunker works from ingested page text only.  It recognises numbered
sections and clauses, keeps an entire table with its section, and records the
clause identifiers that a circular explicitly replaces.  Replacement
relationships are read from the circular wording, never invented.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from helpdesk.ingestion import DocumentText

LOGGER = logging.getLogger(__name__)

_SECTION_RE = re.compile(r"^(?P<id>\d{1,2})\.\s+(?P<title>[A-Z][^\n]*)$")
_CLAUSE_RE = re.compile(r"^(?P<id>\d{1,2}\.\d{1,2})\s+(?P<text>\S.*)$")
_CIRCULAR_ITEM_RE = re.compile(r"^(?P<id>\d{1,2})\.\s+(?P<text>\S.*)$")
_PAGE_HEADER_RE = re.compile(r"^.*\s-\s+page\s+\d+\s*$", re.IGNORECASE)
_REPLACES_RE = re.compile(
    r"replac(?:es|e)\s+"
    r"(?:(?P<partial>the\s+first\s+sentence\s+of)\s+)?"
    r"clauses?\s+"
    r"(?P<targets>\d+(?:\.\d+)?(?:\s*(?:,|and)\s*\d+(?:\.\d+)?)*)",
    re.IGNORECASE,
)
_CLAUSE_NUMBER_RE = re.compile(r"\bclauses?\s+(?P<number>\d+(?:\.\d+)?)", re.IGNORECASE)
_SIGNATURE_RE = re.compile(
    r"^(?:Dean|Controller|Registrar|Director|Head)\b[^.]*$", re.IGNORECASE
)


def _is_signature_line(line: str) -> bool:
    stripped = line.strip()
    return bool(_SIGNATURE_RE.match(stripped)) or stripped == (
        "Northfield Institute of Technology"
    )


class Chunk(BaseModel):
    """A retrievable unit of document text with full provenance."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str
    doc: str
    page: int = Field(ge=1)
    pages: list[int] = Field(default_factory=list)
    doc_date: str | None = None
    effective_from: str | None = None
    doc_title: str = ""
    doc_type: Literal["regulation", "policy", "circular", "unknown"] = "unknown"
    clause_id: str | None = None
    section_id: str | None = None
    section_title: str | None = None
    heading: str | None = None
    text: str
    chunk_type: Literal["clause", "table", "circular", "section"] = "clause"
    replaces: list[str] = Field(default_factory=list)
    replacement_kind: Literal["full", "partial"] | None = None
    replacement_item: str | None = None

    @property
    def search_text(self) -> str:
        """Text enriched with structural context for retrieval."""

        parts = [
            self.doc_title,
            self.section_title,
            f"clause {self.clause_id}" if self.clause_id else None,
            self.heading,
            self.text,
        ]
        return " ".join(part for part in parts if part)

    @property
    def citation(self) -> dict[str, str | int]:
        return {"doc": self.doc, "page": self.page}


def _is_boilerplate(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    if stripped.lower().startswith("northfield institute of technology is a fictional"):
        return True
    if _PAGE_HEADER_RE.match(stripped):
        return True
    if stripped == "NORTHFIELD INSTITUTE OF TECHNOLOGY":
        return True
    return False


def _numbered_lines(document: DocumentText) -> list[tuple[int, str]]:
    """Return (page, line) pairs with repeated page furniture removed."""

    result: list[tuple[int, str]] = []
    for page in document.pages:
        for line in page.text.splitlines():
            if _is_boilerplate(line):
                continue
            if line.strip():
                result.append((page.page, line.strip()))
            else:
                result.append((page.page, ""))
    return result


def _looks_like_table(lines: list[str]) -> bool:
    """Heuristic: many short lines with numeric cells indicate a table."""

    content = [line.strip() for line in lines if line.strip()]
    if len(content) < 4:
        return False
    numeric = sum(
        1
        for line in content
        if re.search(r"(?:Rs\s*[\d,]+|\d+(?:\.\d+)?\s*%|\b\d{1,3}(?:,\d{3})*\b)", line)
    )
    short = sum(1 for line in content if len(line) <= 70)
    return numeric >= 2 and short >= max(3, len(content) // 2)


def _extract_replacement(text: str) -> tuple[list[str], str | None]:
    match = _REPLACES_RE.search(text)
    if not match:
        return [], None
    targets = [
        target.strip()
        for target in re.split(r"\s*(?:,|and)\s*", match.group("targets"))
        if target.strip()
    ]
    kind = "partial" if match.group("partial") else "full"
    return targets, kind


def _first_sentence(text: str) -> str:
    match = re.search(r"^(.+?[.!?])(?:\s|$)", text.strip())
    return match.group(1) if match else text.strip()


def _make_chunk(
    *,
    document: DocumentText,
    index: int,
    page: int,
    pages: list[int],
    text: str,
    chunk_type: str,
    clause_id: str | None,
    section_id: str | None,
    section_title: str | None,
    heading: str | None = None,
    replaces: list[str] | None = None,
    replacement_kind: str | None = None,
    replacement_item: str | None = None,
) -> Chunk:
    stem = Path(document.doc).stem
    label = clause_id or replacement_item or f"block{index}"
    return Chunk(
        chunk_id=f"{stem}:{label}:p{page}:{index}",
        doc=document.doc,
        page=page,
        pages=sorted(set(pages)),
        doc_date=document.date,
        effective_from=document.effective_from,
        doc_title=document.title,
        doc_type=document.doc_type,
        clause_id=clause_id,
        section_id=section_id,
        section_title=section_title,
        heading=heading,
        text=text.strip(),
        chunk_type=chunk_type,  # type: ignore[arg-type]
        replaces=replaces or [],
        replacement_kind=replacement_kind,  # type: ignore[arg-type]
        replacement_item=replacement_item,
    )


def _chunk_structured_document(document: DocumentText) -> list[Chunk]:
    """Chunk regulations and policies by section and numbered clause."""

    lines = _numbered_lines(document)
    chunks: list[Chunk] = []
    section_id: str | None = None
    section_title: str | None = None
    current: list[tuple[int, str]] = []
    current_clause: str | None = None
    current_heading: str | None = None
    seen_content = False

    def flush() -> None:
        nonlocal current, current_clause, current_heading
        content = [(page, line) for page, line in current if line.strip()]
        if content and seen_content:
            # A heading immediately followed by a clause is context, not a chunk.
            if len(content) == 1 and _SECTION_RE.match(content[0][1]):
                current = []
                current_clause = None
                current_heading = None
                return
            pages = [page for page, _ in content]
            text = "\n".join(line for _, line in content)
            chunk_type = "table" if _looks_like_table([line for _, line in content]) else (
                "clause" if current_clause else "section"
            )
            chunks.append(
                _make_chunk(
                    document=document,
                    index=len(chunks),
                    page=content[0][0],
                    pages=pages,
                    text=text,
                    chunk_type=chunk_type,
                    clause_id=current_clause,
                    section_id=section_id,
                    section_title=section_title,
                    heading=current_heading,
                )
            )
        current = []
        current_clause = None
        current_heading = None

    for page, line in lines:
        section_match = _SECTION_RE.match(line)
        if section_match and not _CLAUSE_RE.match(line):
            flush()
            section_id = section_match.group("id")
            section_title = section_match.group("title").strip()
            seen_content = True
            current = [(page, line)]
            continue

        clause_match = _CLAUSE_RE.match(line)
        if clause_match:
            flush()
            current_clause = clause_match.group("id")
            body = clause_match.group("text").strip()
            current_heading = _first_sentence(body)[:120]
            current = [(page, line)]
            continue

        if seen_content:
            current.append((page, line))

    flush()
    return chunks


def _chunk_circular(document: DocumentText) -> list[Chunk]:
    """Chunk a circular by numbered item and capture replacement targets."""

    lines = _numbered_lines(document)
    items: list[tuple[str, list[tuple[int, str]]]] = []
    current_id: str | None = None
    current: list[tuple[int, str]] = []

    for page, line in lines:
        match = _CIRCULAR_ITEM_RE.match(line)
        if match and not _CLAUSE_RE.match(line):
            if current_id is not None:
                items.append((current_id, current))
            current_id = match.group("id")
            current = [(page, line)]
        elif current_id is not None:
            current.append((page, line))
    if current_id is not None:
        items.append((current_id, current))

    chunks: list[Chunk] = []
    for item_id, content in items:
        content = [(page, line) for page, line in content if line.strip()]
        while content and _is_signature_line(content[-1][1]):
            content.pop()
        if not content:
            continue
        text = "\n".join(line for _, line in content)
        replaces, replacement_kind = _extract_replacement(text)
        heading_match = re.match(r"^\d{1,2}\.\s+(.+)$", content[0][1])
        heading = _first_sentence(heading_match.group(1))[:140] if heading_match else None
        chunks.append(
            _make_chunk(
                document=document,
                index=len(chunks),
                page=content[0][0],
                pages=[page for page, _ in content],
                text=text,
                chunk_type="circular",
                clause_id=None,
                section_id=None,
                section_title=None,
                heading=heading,
                replaces=replaces,
                replacement_kind=replacement_kind,
                replacement_item=item_id,
            )
        )
    return chunks


def chunk_document(document: DocumentText) -> list[Chunk]:
    if document.doc_type == "circular":
        return _chunk_circular(document)
    return _chunk_structured_document(document)


def chunk_documents(documents: list[DocumentText]) -> list[Chunk]:
    """Chunk every document and return a stable, ordered list."""

    chunks: list[Chunk] = []
    for document in documents:
        document_chunks = chunk_document(document)
        if not document_chunks:
            LOGGER.warning("No chunks produced for %s", document.doc)
        chunks.extend(document_chunks)
    return chunks
