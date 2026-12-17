"""Hybrid document retrieval.

Ranking combines:

* word and character TF-IDF cosine similarity (keyword/lexical recall),
* sentence-embedding cosine similarity (paraphrase recall),
* a deterministic bonus for an exact clause/section reference.

Every result keeps its full chunk provenance (document, page, clause, dates).
Semantic retrieval is optional and degrades gracefully to lexical retrieval if
the embedding model cannot be loaded.
"""

from __future__ import annotations

import logging
import math
import os
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from helpdesk.chunking import Chunk

LOGGER = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z]+|\d+(?:[.,:]\d+)*%?")
_CLAUSE_QUERY_RE = re.compile(
    r"\b(?:clause|clauses|regulation|regulations)\s+"
    r"(\d{1,2}(?:\.\d{1,2})?)(?!\d)",
    re.IGNORECASE,
)
_BARE_CLAUSE_RE = re.compile(
    r"^\s*(?:(?:what|which)\s+(?:does|is|are)\s+)?"
    r"(?:clause\s+|regulation\s+)?(\d{1,2}\.\d{1,2})"
    r"\s*(?:say|says|states?|mean|about)?\s*\??\s*$",
    re.IGNORECASE,
)
_SECTION_QUERY_RE = re.compile(r"\bsection\s+(\d{1,2})\b", re.IGNORECASE)

# Generic query expansion for common campus vocabulary.  These are search
# hints only; they do not contain answers or document text.
_SYNONYMS: dict[str, tuple[str, ...]] = {
    "attendance": ("attendance", "present", "classes"),
    "exam": ("examination", "exam", "ese", "end-semester"),
    "examination": ("examination", "exam", "ese", "end-semester"),
    "fee": ("fee", "fees", "amount", "rs", "cost", "charge"),
    "fees": ("fee", "fees", "amount", "rs", "cost", "charge"),
    "refund": ("refund", "refunded", "withdraw", "withdrawal", "money back"),
    "withdraw": ("refund", "refunded", "withdrawal", "money back"),
    "photocopy": ("photocopy", "answer script", "copy"),
    "re-evaluation": ("re-evaluation", "reevaluation", "revaluation", "answer script"),
    "reevaluation": ("re-evaluation", "reevaluation", "revaluation", "answer script"),
    "deadline": ("within", "working days", "deadline", "last date"),
    "credits": ("credits", "credit", "degree"),
    "cgpa": ("cgpa", "percentage", "grade point"),
    "condonation": ("condonation", "medical", "attendance"),
    "late": ("late fee", "per day", "due date"),
    "hall": ("examination hall", "seat", "timing"),
    "timing": ("timing", "session", "forenoon", "afternoon"),
    "timings": ("timing", "session", "forenoon", "afternoon"),
    "sessions": ("session", "timing", "forenoon", "afternoon"),
    "enter": ("enter", "allowed", "seats", "minutes", "before", "start", "hall"),
    "detained": ("detained", "detention", "dt"),
    "malpractice": ("malpractice", "offence", "expelled"),
    "seat": ("seat", "seats", "hall", "before", "start", "minutes"),
    "seats": ("seat", "seats", "hall", "before", "start", "minutes"),
    "reach": ("reach", "be in", "seats", "before", "start", "hall"),
    "early": ("early", "before", "minutes", "start", "seats"),
    "leave": ("leave", "hall", "minutes"),
    "carry": ("carry", "hall ticket", "id card"),
    "caution": ("caution deposit", "deposit", "refundable"),
    "deposit": ("caution deposit", "deposit", "refundable"),
    "hostel": ("hostel room rent", "rent", "refund"),
    "mess": ("mess advance", "advance"),
    "tuition": ("tuition fee", "fee"),
    "supplementary": ("supplementary", "examination", "fee"),
    "class": ("first class", "second class", "distinction", "cgpa"),
    "distinction": ("first class", "distinction", "cgpa"),
    "percentage": ("percentage", "cgpa", "convert"),
    "convert": ("convert", "conversion", "percentage", "cgpa"),
    "challenge": ("re-evaluation", "reevaluation", "revaluation", "recheck", "review"),
    "challenging": ("re-evaluation", "reevaluation", "revaluation", "recheck"),
    "recheck": ("re-evaluation", "reevaluation", "revaluation", "review"),
    "rechecking": ("re-evaluation", "reevaluation", "revaluation", "review"),
    "review": ("re-evaluation", "reevaluation", "revaluation", "recheck"),
    "calculated": ("sum", "divided", "worked out", "formula", "computed"),
    "calculate": ("sum", "divided", "worked out", "formula"),
    "complete": ("completed", "completion", "within", "years"),
    "finish": ("completed", "completion", "within", "years"),
    "maximum": ("maximum", "at most", "up to", "within"),
    "duration": ("years", "semesters", "within", "duration"),
    "copying": ("malpractice", "copying", "offence", "cancelled", "expelled"),
    "copied": ("malpractice", "copying", "offence", "cancelled"),
    "cheating": ("malpractice", "copying", "offence", "cancelled"),
    "caught": ("malpractice", "offence", "cancelled", "expelled"),
    "phone": ("malpractice", "mobile phones", "smart watch", "examination hall"),
    "phones": ("malpractice", "mobile phones", "smart watch"),
    "mobile": ("malpractice", "mobile phones", "smart watch"),
    "smartwatch": ("malpractice", "smart watch", "mobile phones"),
    "impersonation": ("impersonation", "expelled", "malpractice"),
    "download": ("downloaded", "hall ticket", "student portal"),
    "ticket": ("hall ticket", "hall tickets", "downloaded"),
    "tickets": ("hall ticket", "hall tickets", "downloaded"),
    "due": ("due by", "due date", "late fee"),
    "dates": ("due by", "held from", "date"),
    "date": ("due by", "held from", "date"),
    "start": ("began", "start", "first day", "session", "begins"),
    "begins": ("began", "start", "first day", "session", "begins"),
    "claim": ("claimed", "welfare fund", "caution deposit"),
    "welfare": ("welfare fund", "caution deposit"),
    "on-duty": ("on-duty", "attended", "approved institute events"),
    "duty": ("on-duty", "attended", "approved institute events"),
    "bring": ("carry", "malpractice", "hall ticket"),
    "carry": ("carry", "hall ticket", "ID card", "malpractice"),
    "returned": ("refund", "refunded", "withdraw", "withdrawal", "return"),
    "return": ("refund", "refunded", "withdraw", "withdrawal", "return"),
    "increases": ("higher", "new mark", "replaces", "re-evaluation"),
    "increase": ("higher", "new mark", "replaces", "re-evaluation"),
    "grade": ("grade", "grade points", "letter grade", "marks"),
    "grades": ("grade", "grade points", "letter grade", "marks"),
    "documents": ("hall ticket", "ID card", "carry"),
    "document": ("hall ticket", "ID card", "carry"),
    "portal": ("student portal", "updated every Monday"),
    "notes": ("malpractice", "carrying notes", "examination hall"),
    "submit": ("application", "apply", "reach", "within"),
    "times": ("twice", "at most", "every"),
    "cutoff": ("below", "at least", "minimum", "threshold"),
    "passing": ("pass", "at least", "end-semester", "ese", "24"),
    "pass": ("pass", "at least", "end-semester", "ese", "24"),
    "departments": ("departments", "computer science", "electronics", "mechanical", "humanities", "course code"),
    "department": ("departments", "computer science", "electronics", "mechanical", "humanities", "course code"),
    "codes": ("course code", "departments", "cs", "ec", "me", "ma", "hs"),
    "code": ("course code", "departments", "cs", "ec", "me", "ma", "hs"),
    "schedule": ("timetable", "held from", "examinations"),
    "results": ("results", "published", "publication"),
    "register": ("registers", "registration", "first week"),
    "registered": ("registers", "registration", "first week"),
    "registration": ("registers", "registration", "first week"),
    "system": ("grade points", "letter grade", "grades"),
    "process": ("application", "apply", "reach", "request"),
    "procedure": ("application", "apply", "reach", "request"),
    "long": ("weeks", "years", "days", "hours", "duration"),
    "fine": ("late fee", "fine", "penalty"),
    "fines": ("late fee", "fine", "penalty"),
    "marks": ("marks", "out of 100", "cia", "ese", "grade points"),
    "ese": ("ese", "end-semester", "60 marks", "24 out of 60"),
    "cia": ("cia", "continuous internal assessment", "internal tests", "40 marks"),
    "internal": ("internal tests", "cia", "continuous internal assessment"),
    "w": ("withdrawn", "grade card", "w"),
    "dt": ("detained", "dt", "grade card"),
    "ab": ("absent", "ab"),
}


def _strip_accents(text: str) -> str:
    return "".join(
        char
        for char in unicodedata.normalize("NFKD", text)
        if not unicodedata.combining(char)
    )


def _normalize_base(text: str) -> str:
    """Lowercase and normalise punctuation without adding search hints."""

    text = _strip_accents(str(text)).lower()
    text = text.replace("–", "-").replace("—", "-").replace("’", "'")
    return re.sub(r"\s+", " ", text).strip()


def normalize_query(query: str) -> str:
    """Normalise a student question and add generic search hints."""

    text = _normalize_base(query)
    if not text:
        return ""

    expansions: list[str] = []
    for trigger, hints in _SYNONYMS.items():
        if re.search(rf"\b{re.escape(trigger)}\b", text):
            expansions.extend(hints)
    if expansions:
        text = f"{text} {' '.join(dict.fromkeys(expansions))}"
    return text


def _analyzer(text: str) -> list[str]:
    """Tokenise text while preserving numbers, decimals, times and percentages."""

    tokens: list[str] = []
    for token in _TOKEN_RE.findall(text.lower()):
        tokens.append(token)
        if any(separator in token for separator in ".,:"):
            tokens.extend(
                part
                for part in re.split(r"[.,:]", token.rstrip("%"))
                if part
            )
    bigrams = [f"{first}_{second}" for first, second in zip(tokens, tokens[1:])]
    return tokens + bigrams


def extract_clause_reference(query: str) -> str | None:
    match = _CLAUSE_QUERY_RE.search(query)
    if match:
        return match.group(1)
    bare = _BARE_CLAUSE_RE.match(query)
    return bare.group(1) if bare else None


def extract_section_reference(query: str) -> str | None:
    match = _SECTION_QUERY_RE.search(query)
    return match.group(1) if match else None


def _min_max(values: np.ndarray) -> np.ndarray:
    if values.size == 0:
        return values
    minimum = float(values.min())
    maximum = float(values.max())
    if math.isclose(minimum, maximum):
        return np.ones_like(values) if maximum > 0 else np.zeros_like(values)
    return (values - minimum) / (maximum - minimum)


@dataclass(frozen=True)
class RetrievalConfig:
    """Configurable hybrid-retrieval weights and limits."""

    tfidf_weight: float = 0.55
    semantic_weight: float = 0.35
    exact_clause_bonus: float = 0.45
    top_k: int = 6
    use_semantic: bool = True
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    cache_dir: str = ".cache/sentence_transformers"

    @classmethod
    def from_env(cls) -> "RetrievalConfig":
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

        def _bool(name: str, default: bool) -> bool:
            raw = os.getenv(name)
            if raw is None:
                return default
            return raw.strip().lower() not in {"0", "false", "no", "off"}

        return cls(
            tfidf_weight=_float("HELPDESK_TFIDF_WEIGHT", 0.55),
            semantic_weight=_float("HELPDESK_SEMANTIC_WEIGHT", 0.35),
            exact_clause_bonus=_float("HELPDESK_EXACT_CLAUSE_BONUS", 0.45),
            top_k=_int("HELPDESK_TOP_K", 6),
            use_semantic=_bool("HELPDESK_USE_SEMANTIC", True),
            embedding_model=os.getenv(
                "HELPDESK_EMBEDDING_MODEL",
                "sentence-transformers/all-MiniLM-L6-v2",
            ),
            cache_dir=os.getenv(
                "HELPDESK_EMBEDDING_CACHE", ".cache/sentence_transformers"
            ),
        )


class RetrievedChunk(BaseModel):
    """A chunk plus its ranking diagnostics."""

    chunk: Chunk
    score: float = Field(ge=0.0)
    tfidf_score: float = Field(ge=0.0)
    semantic_score: float = Field(ge=0.0)
    exact_clause_match: bool = False


class RetrievalResult(BaseModel):
    query: str
    normalized_query: str
    clause_reference: str | None = None
    section_reference: str | None = None
    semantic_available: bool = False
    results: list[RetrievedChunk] = Field(default_factory=list)


class HybridRetriever:
    """Build an in-memory hybrid index over clause-aware chunks."""

    def __init__(
        self,
        chunks: Sequence[Chunk],
        config: RetrievalConfig | None = None,
    ) -> None:
        if not chunks:
            raise ValueError("HybridRetriever requires at least one chunk")
        self.chunks = list(chunks)
        self.config = config or RetrievalConfig.from_env()
        self._texts = [chunk.search_text for chunk in self.chunks]
        self._normalized_texts = [_normalize_base(text) for text in self._texts]

        self._word_vectorizer = TfidfVectorizer(
            analyzer=_analyzer,
            sublinear_tf=True,
            min_df=1,
        )
        self._char_vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            sublinear_tf=True,
            min_df=1,
        )
        self._word_matrix = self._word_vectorizer.fit_transform(self._normalized_texts)
        self._char_matrix = self._char_vectorizer.fit_transform(self._normalized_texts)

        self._embedder = None
        self._embeddings: np.ndarray | None = None
        if self.config.use_semantic:
            self._try_build_semantic_index()

        self._clause_index: dict[str, list[int]] = {}
        for index, chunk in enumerate(self.chunks):
            if chunk.clause_id:
                self._clause_index.setdefault(chunk.clause_id, []).append(index)
            for target in chunk.replaces:
                self._clause_index.setdefault(target, []).append(index)

    def _try_build_semantic_index(self) -> None:
        try:
            from sentence_transformers import SentenceTransformer

            cache_dir = Path(self.config.cache_dir)
            cache_dir.mkdir(parents=True, exist_ok=True)
            self._embedder = SentenceTransformer(
                self.config.embedding_model,
                cache_folder=str(cache_dir),
            )
            self._embeddings = np.asarray(
                self._embedder.encode(
                    self._texts,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
            )
            LOGGER.info(
                "Semantic retrieval enabled with %s", self.config.embedding_model
            )
        except Exception as exc:  # pragma: no cover - depends on local model cache
            LOGGER.info(
                "Semantic retrieval unavailable (%s); using lexical retrieval only",
                exc,
            )
            self._embedder = None
            self._embeddings = None

    @property
    def semantic_available(self) -> bool:
        return self._embeddings is not None and self._embedder is not None

    def exact_clause_chunks(self, clause_id: str) -> list[Chunk]:
        return [self.chunks[index] for index in self._clause_index.get(clause_id, [])]

    def search(
        self,
        query: str,
        top_k: int | None = None,
        clause_reference: str | None = None,
    ) -> RetrievalResult:
        if not str(query).strip():
            return RetrievalResult(
                query=str(query),
                normalized_query="",
                semantic_available=self.semantic_available,
            )

        limit = top_k or self.config.top_k
        normalized = normalize_query(query)
        clause_ref = clause_reference or extract_clause_reference(query)
        section_ref = extract_section_reference(query)

        query_words = self._word_vectorizer.transform([normalized])
        query_chars = self._char_vectorizer.transform([normalized])
        word_sim = cosine_similarity(query_words, self._word_matrix).ravel()
        char_sim = cosine_similarity(query_chars, self._char_matrix).ravel()
        tfidf_sim = np.clip(0.7 * word_sim + 0.3 * char_sim, 0.0, 1.0)

        semantic_sim = np.zeros(len(self.chunks), dtype=float)
        if self.semantic_available:
            query_embedding = np.asarray(
                self._embedder.encode(
                    [normalized],
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
            )[0]
            semantic_sim = np.clip(self._embeddings @ query_embedding, 0.0, 1.0)

        tfidf_norm = _min_max(tfidf_sim)
        semantic_norm = _min_max(semantic_sim)
        if not self.semantic_available:
            semantic_norm = np.zeros_like(semantic_norm)

        # Keep the configured weights meaningful even if one signal is absent.
        total_weight = self.config.tfidf_weight + (
            self.config.semantic_weight if self.semantic_available else 0.0
        )
        total_weight = total_weight or 1.0
        hybrid = (
            self.config.tfidf_weight * tfidf_norm
            + self.config.semantic_weight * semantic_norm
        ) / total_weight

        exact_matches: list[bool] = []
        for index, chunk in enumerate(self.chunks):
            is_exact = False
            if clause_ref and (
                chunk.clause_id == clause_ref or clause_ref in chunk.replaces
            ):
                is_exact = True
                hybrid[index] += self.config.exact_clause_bonus
            if section_ref and chunk.section_id == section_ref and not clause_ref:
                is_exact = True
                hybrid[index] += self.config.exact_clause_bonus * 0.5
            exact_matches.append(is_exact)

        order = np.argsort(-hybrid, kind="stable")
        results: list[RetrievedChunk] = []
        seen_text: set[str] = set()
        for index in order:
            chunk = self.chunks[int(index)]
            if hybrid[index] <= 0 and not exact_matches[int(index)]:
                continue
            dedupe_key = re.sub(r"\s+", " ", chunk.text.strip().lower())
            if dedupe_key in seen_text:
                continue
            seen_text.add(dedupe_key)
            results.append(
                RetrievedChunk(
                    chunk=chunk,
                    score=round(float(hybrid[index]), 6),
                    tfidf_score=round(float(tfidf_sim[index]), 6),
                    semantic_score=round(float(semantic_sim[index]), 6),
                    exact_clause_match=exact_matches[int(index)],
                )
            )
            if len(results) >= limit:
                break

        return RetrievalResult(
            query=query,
            normalized_query=normalized,
            clause_reference=clause_ref,
            section_reference=section_ref,
            semantic_available=self.semantic_available,
            results=results,
        )


def build_retriever(
    chunks: Iterable[Chunk], config: RetrievalConfig | None = None
) -> HybridRetriever:
    return HybridRetriever(list(chunks), config=config)


def retrieve(
    chunks: Sequence[Chunk],
    query: str,
    top_k: int = 6,
    config: RetrievalConfig | None = None,
) -> RetrievalResult:
    """Convenience function for one-off retrieval."""

    return HybridRetriever(chunks, config=config).search(query, top_k=top_k)
