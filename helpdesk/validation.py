"""Evidence sufficiency and citation validation.

Validation is deliberately independent of Gemini's confidence.  A response is
only accepted when the retrieved evidence covers the question's content terms,
and every citation must match a document/page that was actually retrieved.
"""

from __future__ import annotations

import re
from typing import Sequence

from helpdesk.models import GeneratedAnswer, HelpDeskResponse, Source
from helpdesk.rule_resolver import ResolvedChunk

_CONTACT_RE = re.compile(
    r"\b(?:phone|telephone|mobile|email|e-mail|contact\s+(?:number|details))\b",
    re.IGNORECASE,
)
_CONTACT_EVIDENCE_RE = re.compile(
    r"(?:phone|telephone|mobile|email|e-mail|contact\s+(?:number|details))",
    re.IGNORECASE,
)
_GENERIC_TERMS = {
    "what", "which", "who", "whom", "whose", "when", "where", "why", "how",
    "is", "are", "was", "were", "do", "does", "did", "can", "could", "will",
    "would", "should", "shall", "may", "might", "must", "i", "my", "me", "we",
    "our", "you", "your", "the", "a", "an", "of", "to", "for", "in", "on",
    "at", "by", "with", "from", "and", "or", "if", "it", "its", "this", "that",
    "these", "those", "there", "be", "been", "being", "have", "has", "had",
    "get", "got", "give", "tell", "please", "much", "many", "minimum",
    "required", "need", "needed", "about", "according", "say", "says", "apply",
    "application", "available", "allowed", "possible", "under", "after",
    "before", "during", "into", "over", "than", "then", "also", "any", "all",
    "rule", "rules", "mean", "means", "meaning", "explain", "current",
    "currently", "now", "latest", "new", "difference", "between",
}

# Paraphrases that should count as evidence coverage.  These are language
# hints only; they never supply facts or bypass citation validation.
_TERM_HINTS: dict[str, tuple[str, ...]] = {
    "early": ("before", "prior", "minutes", "start"),
    "reach": ("be in", "arrive", "enter", "seat", "seats"),
    "exam": ("examination", "session", "ese"),
    "examination": ("exam", "session", "ese"),
    "seat": ("seats", "hall", "be in"),
    "seats": ("seat", "hall"),
    "hall": ("seat", "seats"),
    "caution": ("deposit",),
    "deposit": ("caution", "refundable"),
    "class": ("cgpa", "distinction", "first class", "second class"),
    "first": ("first class", "distinction"),
    "distinction": ("first class", "cgpa"),
    "percentage": ("cgpa", "convert"),
    "convert": ("percentage", "cgpa"),
    "require": ("must", "required", "allowed"),
    "hostel": ("room rent", "rent"),
    "mess": ("advance",),
    "tuition": ("fee",),
    "supplementary": ("supplementary", "examination"),
    "photocopy": ("answer script", "copy"),
    "re-evaluation": ("re-evaluation", "revaluation"),
}


def _stem_variants(term: str) -> set[str]:
    variants = {term}
    if term.endswith("ies") and len(term) > 4:
        variants.add(term[:-3] + "y")
    if term.endswith("es") and len(term) > 3:
        variants.add(term[:-2])
    if term.endswith("s") and len(term) > 3:
        variants.add(term[:-1])
    if term.endswith("ing") and len(term) > 5:
        variants.add(term[:-3])
    if term.endswith("ed") and len(term) > 4:
        variants.add(term[:-2])
    return variants


def content_terms(question: str) -> list[str]:
    tokens = re.findall(r"[A-Za-z][A-Za-z\-]{2,}|\d+(?:\.\d+)?", question.lower())
    terms: list[str] = []
    for token in tokens:
        token = token.strip("-")
        if not token or token in _GENERIC_TERMS:
            continue
        # A calendar year selects which rule applies; it is not a content term.
        if re.fullmatch(r"(?:19|20)\d{2}", token):
            continue
        if token not in terms:
            terms.append(token)
    return terms


def _term_in_text(term: str, text: str) -> bool:
    for variant in _stem_variants(term):
        if len(variant) >= 3 and re.search(rf"\b{re.escape(variant)}", text):
            return True
    for hint in _TERM_HINTS.get(term, ()):
        if re.search(rf"\b{re.escape(hint)}", text):
            return True
    return False


def evidence_text(evidence: Sequence[ResolvedChunk]) -> str:
    parts: list[str] = []
    for chunk in evidence:
        parts.extend(
            [
                chunk.doc,
                chunk.doc_title,
                chunk.heading or "",
                chunk.section_title or "",
                chunk.text,
            ]
        )
    return " ".join(parts).lower()


def term_coverage(question: str, evidence: Sequence[ResolvedChunk]) -> float:
    terms = content_terms(question)
    if not terms:
        return 0.0
    text = evidence_text(evidence)
    matched = sum(1 for term in terms if _term_in_text(term, text))
    return matched / len(terms)


def evidence_sufficient(
    question: str, evidence: Sequence[ResolvedChunk]
) -> tuple[bool, str]:
    """Decide whether the retrieved evidence can support an answer."""

    if not evidence:
        return False, "no evidence retrieved"

    text = evidence_text(evidence)
    if _CONTACT_RE.search(question) and not _CONTACT_EVIDENCE_RE.search(text):
        return False, "contact details are not present in the documents"

    terms = content_terms(question)
    if not terms:
        return False, "the question has no searchable content"

    coverage = term_coverage(question, evidence)
    if coverage < 0.34:
        return False, f"only {coverage:.0%} of question terms appear in the evidence"
    return True, "evidence covers the question"


def allowed_sources(evidence: Sequence[ResolvedChunk]) -> set[tuple[str, int]]:
    allowed: set[tuple[str, int]] = set()
    for chunk in evidence:
        if chunk.sources:
            for source in chunk.sources:
                allowed.add((source.doc, source.page))
        else:
            allowed.add((chunk.doc, chunk.page))
    return allowed


def _dedupe_sources(sources: Sequence[Source]) -> list[Source]:
    seen: set[tuple[str, int]] = set()
    result: list[Source] = []
    for source in sources:
        key = (source.doc, source.page)
        if key in seen:
            continue
        seen.add(key)
        result.append(Source(doc=source.doc, page=source.page))
    return result


def _refusal(reason: str) -> HelpDeskResponse:
    return HelpDeskResponse(
        answer=f"I don't know. {reason}",
        sources=[],
        dont_know=True,
    )


def validate_response(
    response: GeneratedAnswer,
    evidence: Sequence[ResolvedChunk],
    question: str | None = None,
) -> HelpDeskResponse:
    """Validate structure, sufficiency, and every citation."""

    answer = (response.answer or "").strip()
    if not answer:
        return _refusal("I could not produce a supported answer.")

    if question:
        sufficient, reason = evidence_sufficient(question, evidence)
        if not sufficient:
            return _refusal(
                "The supplied documents do not contain enough information to answer that."
            )

    allowed = allowed_sources(evidence)
    citations = [
        source
        for source in response.sources
        if (source.doc, source.page) in allowed
    ]
    citations = _dedupe_sources(citations)

    if response.dont_know:
        return HelpDeskResponse(
            answer=answer,
            sources=citations,
            dont_know=True,
        )

    if not citations:
        return _refusal("I could not verify a document citation for that answer.")

    # Reject answers that name a document outside the retrieved evidence.
    mentioned_docs = set(re.findall(r"[\w\-]+\.pdf", answer, re.IGNORECASE))
    if mentioned_docs and not mentioned_docs.issubset({doc for doc, _ in allowed}):
        return _refusal("The answer cited a document that was not in the evidence.")

    lowered = answer.lower()
    if lowered.startswith("i don't know") or lowered.startswith("i do not know"):
        return HelpDeskResponse(answer=answer, sources=citations, dont_know=True)

    return HelpDeskResponse(answer=answer, sources=citations, dont_know=False)
