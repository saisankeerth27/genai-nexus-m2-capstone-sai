"""Resolve circular replacements against the academic regulations.

Replacement relationships come exclusively from the circular wording captured
during chunking (``replaces clause 3.1``, ``replaces the first sentence of
clause 3.5``, ``replaces clauses 7.2 and 7.3``).  The resolver applies the
circular's effective date, reconstructs partial replacements, preserves both
sources, and reports targets it cannot resolve rather than guessing.
"""

from __future__ import annotations

import logging
import re
from datetime import date, timedelta
from typing import Iterable, Literal, Sequence

from pydantic import BaseModel, Field

from helpdesk.chunking import Chunk

LOGGER = logging.getLogger(__name__)

_ACADEMIC_YEAR_RE = re.compile(r"\b(20\d{2})\s*[-–]\s*(20\d{2}|\d{2})\b")
_YEAR_RE = re.compile(r"\b(20\d{2})\b")
_ISO_DATE_RE = re.compile(r"\b(20\d{2}-\d{2}-\d{2})\b")
_ITEM_NUMBER_RE = re.compile(r"^\d{1,2}\.\s+")
_REPLACEMENT_NOTE_RE = re.compile(
    r"\((?:this\s+)?replac(?:es|e)\s+[^)]*\)", re.IGNORECASE
)
_CLAUSE_NUMBER_RE = re.compile(r"^\d{1,2}\.\d{1,2}\s+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


class EvidenceSource(BaseModel):
    doc: str
    page: int = Field(ge=1)


class Replacement(BaseModel):
    """One explicit circular replacement of a target clause."""

    target_clause: str
    target_doc: str
    source_chunk_id: str
    source_doc: str
    source_page: int = Field(ge=1)
    source_item: str | None = None
    effective_from: str
    kind: Literal["full", "partial"] = "full"
    new_text: str


class ResolvedClause(BaseModel):
    """The currently effective text of a clause and where it came from."""

    clause_id: str
    doc: str
    page: int = Field(ge=1)
    text: str
    sources: list[EvidenceSource]
    status: Literal["original", "replaced", "partial"] = "original"
    replacement: Replacement | None = None
    original_text: str | None = None
    notes: list[str] = Field(default_factory=list)


class ResolvedChunk(BaseModel):
    """A retrieval-ready evidence unit after rule resolution."""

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
    sources: list[EvidenceSource] = Field(default_factory=list)
    is_replacement: bool = False
    is_partial: bool = False
    original_text: str | None = None
    notes: list[str] = Field(default_factory=list)

    @property
    def citation(self) -> dict[str, str | int]:
        return {"doc": self.doc, "page": self.page}


def _normalise_space(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _strip_item_and_note(text: str) -> str:
    text = _ITEM_NUMBER_RE.sub("", text.strip())
    text = _REPLACEMENT_NOTE_RE.sub("", text)
    text = re.sub(r"\s+([.,;:])", r"\1", text)
    return _normalise_space(text)


def _sentences(text: str) -> list[str]:
    return [part.strip() for part in _SENTENCE_SPLIT_RE.split(text.strip()) if part.strip()]


def _new_sentence(text: str) -> str:
    """Extract the rule sentence that follows a replacement note."""

    cleaned = _strip_item_and_note(text)
    parts = _sentences(cleaned)
    if not parts:
        return cleaned
    # Skip a short item label such as "Detention." and return the rule sentence.
    if len(parts) > 1 and len(parts[0].split()) <= 4 and not re.search(r"\d", parts[0]):
        return parts[1]
    return parts[0]


def _partial_text(original_text: str, new_sentence: str) -> str:
    """Replace the first rule sentence while keeping the rest of the clause."""

    body = _normalise_space(_CLAUSE_NUMBER_RE.sub("", original_text.strip()))
    parts = _sentences(body)
    if not parts:
        return new_sentence

    if len(parts) >= 2 and len(parts[0].split()) <= 4 and not re.search(r"\d", parts[0]):
        # Keep a short label ("Detention.") and replace the following sentence.
        rebuilt = [parts[0], new_sentence, *parts[2:]]
    else:
        rebuilt = [new_sentence, *parts[1:]]
    return " ".join(rebuilt)


def infer_as_of(query: str, default: str | None = None) -> str:
    """Infer the date whose rules the question is asking about.

    Explicit dates and academic years in the question override "today".  This
    is what lets a historical question see the older regulation rather than a
    later circular.
    """

    today = default or date.today().isoformat()
    text = str(query)

    iso = _ISO_DATE_RE.search(text)
    if iso:
        if re.search(r"\b(?:before|prior to)\b", text, re.IGNORECASE):
            return (
                date.fromisoformat(iso.group(1)) - timedelta(days=1)
            ).isoformat()
        return iso.group(1)

    academic = _ACADEMIC_YEAR_RE.search(text)
    if academic:
        end_year = academic.group(2)
        end = int(end_year) if len(end_year) == 4 else int(f"20{end_year}")
        return date(end, 6, 30).isoformat()

    months = {
        "january": 1, "february": 2, "march": 3, "april": 4, "may": 5,
        "june": 6, "july": 7, "august": 8, "september": 9, "october": 10,
        "november": 11, "december": 12,
    }
    before_date = re.search(
        r"\b(?:before|prior to|until)\s+(?:the\s+)?(?:(\d{1,2})\s+)?"
        r"(january|february|march|april|may|june|july|august|september|"
        r"october|november|december)\s+(20\d{2})\b",
        text,
        re.IGNORECASE,
    )
    if before_date:
        day = int(before_date.group(1)) if before_date.group(1) else 1
        month = months[before_date.group(2).lower()]
        return (
            date(int(before_date.group(3)), month, day) - timedelta(days=1)
        ).isoformat()

    # Questions about the rule before a circular (or the old/original rule)
    # should resolve against the pre-circular regulations.
    if re.search(
        r"\b(?:before|prior to|until)\b[^?]{0,50}\b(?:circular|rule\s+change|"
        r"replacement|new\s+rules?|updated?\s+rules?)\b",
        text,
        re.IGNORECASE,
    ):
        return "2025-12-31"
    if re.search(
        r"\b(?:old|previous|original|earlier|former)\s+(?:rule|rules|regulation|"
        r"regulations|policy|attendance|condonation|re-?evaluation|photocopy|fee)\b",
        text,
        re.IGNORECASE,
    ) and not _YEAR_RE.search(text):
        return "2025-12-31"

    if re.search(r"\blast year\b", text, re.IGNORECASE):
        return (date.fromisoformat(today) - timedelta(days=365)).isoformat()

    years = _YEAR_RE.findall(text)
    if years:
        return date(int(years[0]), 12, 31).isoformat()

    return today


class RuleResolver:
    """Build and apply an effective-rule registry from the document chunks."""

    def __init__(self, chunks: Sequence[Chunk]) -> None:
        self.chunks = list(chunks)
        self._clause_index: dict[str, list[Chunk]] = {}
        for chunk in self.chunks:
            if chunk.clause_id:
                self._clause_index.setdefault(chunk.clause_id, []).append(chunk)

        self.replacements: list[Replacement] = []
        self.unresolved_conflicts: list[str] = []
        self._by_target: dict[tuple[str, str], list[Replacement]] = {}
        self._build_replacements()

    def _find_target(self, target: str, source: Chunk) -> Chunk | None:
        candidates = self._clause_index.get(target, [])
        if not candidates:
            return None
        source_text = source.text.lower()
        if "academic regulations" in source_text:
            preferred = [c for c in candidates if c.doc_type == "regulation"]
        elif "fee" in source_text and "refund" in source_text:
            preferred = [c for c in candidates if c.doc_type == "policy"]
        else:
            preferred = [c for c in candidates if c.doc_type == "regulation"]
        pool = preferred or candidates
        return sorted(pool, key=lambda c: (c.doc, c.page))[0]

    def _build_replacements(self) -> None:
        for chunk in self.chunks:
            if not chunk.replaces:
                continue
            effective = chunk.effective_from or chunk.doc_date
            if not effective:
                self.unresolved_conflicts.append(
                    f"{chunk.doc} item {chunk.replacement_item}: replacement has no effective date"
                )
                continue
            kind: Literal["full", "partial"] = (
                "partial" if chunk.replacement_kind == "partial" else "full"
            )
            new_text = _new_sentence(chunk.text) if kind == "partial" else _strip_item_and_note(chunk.text)
            for target in chunk.replaces:
                target_chunk = self._find_target(target, chunk)
                if target_chunk is None:
                    message = (
                        f"{chunk.doc} item {chunk.replacement_item} replaces "
                        f"clause {target}, but no such clause was found"
                    )
                    self.unresolved_conflicts.append(message)
                    LOGGER.warning(message)
                    continue
                replacement = Replacement(
                    target_clause=target,
                    target_doc=target_chunk.doc,
                    source_chunk_id=chunk.chunk_id,
                    source_doc=chunk.doc,
                    source_page=chunk.page,
                    source_item=chunk.replacement_item,
                    effective_from=effective,
                    kind=kind,
                    new_text=new_text,
                )
                self.replacements.append(replacement)
                self._by_target.setdefault(
                    (target_chunk.doc, target), []
                ).append(replacement)

        # If two circulars claim the same target with the same effective date,
        # applicability is genuinely ambiguous; keep both and record it.
        for (target_doc, target), replacements in self._by_target.items():
            latest_dates = [r.effective_from for r in replacements]
            if len(latest_dates) != len(set(latest_dates)):
                self.unresolved_conflicts.append(
                    f"Conflicting replacements for {target_doc} clause {target}"
                )

    def _active_replacement(
        self, target_doc: str, clause_id: str, as_of: str
    ) -> Replacement | None:
        candidates = [
            replacement
            for replacement in self._by_target.get((target_doc, clause_id), [])
            if replacement.effective_from <= as_of
        ]
        if not candidates:
            return None
        return max(candidates, key=lambda replacement: replacement.effective_from)

    def resolve_clause(
        self,
        clause_id: str,
        as_of: str | None = None,
        doc: str | None = None,
    ) -> ResolvedClause | None:
        candidates = self._clause_index.get(clause_id, [])
        if doc is not None:
            candidates = [candidate for candidate in candidates if candidate.doc == doc]
        if not candidates:
            return None
        target = sorted(
            candidates,
            key=lambda candidate: (
                0 if candidate.doc_type == "regulation" else 1,
                candidate.doc,
                candidate.page,
            ),
        )[0]

        effective_as_of = as_of or date.today().isoformat()
        replacement = self._active_replacement(target.doc, clause_id, effective_as_of)
        original_source = EvidenceSource(doc=target.doc, page=target.page)
        if replacement is None:
            return ResolvedClause(
                clause_id=clause_id,
                doc=target.doc,
                page=target.page,
                text=target.text,
                sources=[original_source],
                status="original",
                original_text=target.text,
            )

        if replacement.kind == "partial":
            text = _partial_text(target.text, replacement.new_text)
            status: Literal["original", "replaced", "partial"] = "partial"
            sources = [
                EvidenceSource(doc=replacement.source_doc, page=replacement.source_page),
                original_source,
            ]
            notes = [
                f"The first sentence of clause {clause_id} was replaced by "
                f"{replacement.source_doc} from {replacement.effective_from}."
            ]
        else:
            text = replacement.new_text
            status = "replaced"
            sources = [
                EvidenceSource(doc=replacement.source_doc, page=replacement.source_page)
            ]
            notes = [
                f"Clause {clause_id} was replaced by {replacement.source_doc} "
                f"from {replacement.effective_from}."
            ]

        return ResolvedClause(
            clause_id=clause_id,
            doc=replacement.source_doc,
            page=replacement.source_page,
            text=text,
            sources=sources,
            status=status,
            replacement=replacement,
            original_text=target.text,
            notes=notes,
        )

    def _from_chunk(
        self,
        chunk: Chunk,
        *,
        text: str | None = None,
        sources: list[EvidenceSource] | None = None,
        is_replacement: bool = False,
        is_partial: bool = False,
        original_text: str | None = None,
        notes: list[str] | None = None,
    ) -> ResolvedChunk:
        return ResolvedChunk(
            chunk_id=chunk.chunk_id,
            doc=chunk.doc,
            page=chunk.page,
            pages=chunk.pages,
            doc_date=chunk.doc_date,
            effective_from=chunk.effective_from,
            doc_title=chunk.doc_title,
            doc_type=chunk.doc_type,
            clause_id=chunk.clause_id,
            section_id=chunk.section_id,
            section_title=chunk.section_title,
            heading=chunk.heading,
            text=text or chunk.text,
            chunk_type=chunk.chunk_type,
            sources=sources or [EvidenceSource(doc=chunk.doc, page=chunk.page)],
            is_replacement=is_replacement,
            is_partial=is_partial,
            original_text=original_text,
            notes=notes or [],
        )

    def _from_resolved(self, resolved: ResolvedClause, base: Chunk) -> ResolvedChunk:
        return ResolvedChunk(
            chunk_id=f"resolved:{base.doc}:{resolved.clause_id}:{resolved.replacement.effective_from if resolved.replacement else 'current'}",
            doc=resolved.doc,
            page=resolved.page,
            pages=sorted({source.page for source in resolved.sources}),
            doc_date=base.doc_date,
            effective_from=resolved.replacement.effective_from if resolved.replacement else base.effective_from,
            doc_title=base.doc_title,
            doc_type=base.doc_type,
            clause_id=resolved.clause_id,
            section_id=base.section_id,
            section_title=base.section_title,
            heading=base.heading,
            text=resolved.text,
            chunk_type="clause",
            sources=resolved.sources,
            is_replacement=resolved.status != "original",
            is_partial=resolved.status == "partial",
            original_text=resolved.original_text,
            notes=resolved.notes,
        )

    def resolve_results(
        self,
        results: Iterable[object],
        as_of: str | None = None,
    ) -> list[ResolvedChunk]:
        """Apply replacements to retrieved chunks while preserving rank order."""

        effective_as_of = as_of or date.today().isoformat()
        resolved_results: list[ResolvedChunk] = []
        covered_sources: set[str] = set()
        seen_text: set[str] = set()

        for item in results:
            chunk: Chunk = getattr(item, "chunk", item)
            if not isinstance(chunk, Chunk):
                continue

            # A historical question must not see a rule that took effect later.
            if chunk.effective_from and chunk.effective_from > effective_as_of:
                continue

            if chunk.doc_type in {"regulation", "policy"} and chunk.clause_id:
                resolved = self.resolve_clause(
                    chunk.clause_id, as_of=effective_as_of, doc=chunk.doc
                )
                if resolved is not None and resolved.status != "original":
                    evidence = self._from_resolved(resolved, chunk)
                    if resolved.replacement:
                        covered_sources.add(resolved.replacement.source_chunk_id)
                else:
                    evidence = self._from_chunk(chunk)
            else:
                if chunk.chunk_id in covered_sources:
                    continue
                evidence = self._from_chunk(chunk)

            text_key = _normalise_space(evidence.text).lower()
            if text_key in seen_text:
                continue
            seen_text.add(text_key)
            resolved_results.append(evidence)

        return resolved_results

    def replacement_summary(self) -> list[dict[str, str]]:
        return [
            {
                "target": replacement.target_clause,
                "target_doc": replacement.target_doc,
                "source": replacement.source_doc,
                "item": replacement.source_item or "",
                "effective_from": replacement.effective_from,
                "kind": replacement.kind,
            }
            for replacement in self.replacements
        ]
