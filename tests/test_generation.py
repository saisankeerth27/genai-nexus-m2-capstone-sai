"""Tests for generation, fallback composition, and citation validation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from helpdesk.chunking import chunk_documents
from helpdesk.composer import ExtractiveComposer
from helpdesk.generation import (
    AnswerGenerator,
    GeminiGenerator,
    GenerationConfig,
    build_prompt,
)
from helpdesk.ingestion import ingest_documents
from helpdesk.models import GeneratedAnswer, Source
from helpdesk.retrieval import HybridRetriever, RetrievalConfig
from helpdesk.rule_resolver import RuleResolver, infer_as_of
from helpdesk.validation import (
    evidence_sufficient,
    term_coverage,
    validate_response,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "documents"
QUESTIONS_PATH = Path(__file__).resolve().parents[1] / "data" / "questions" / "sample_questions.json"


@pytest.fixture(scope="module")
def chunks():
    if not DATA_DIR.is_dir():
        pytest.skip("supplied data pack is not present")
    return chunk_documents(ingest_documents(DATA_DIR).documents)


@pytest.fixture(scope="module")
def retriever(chunks) -> HybridRetriever:
    return HybridRetriever(chunks, RetrievalConfig(use_semantic=False, top_k=6))


@pytest.fixture(scope="module")
def resolver(chunks) -> RuleResolver:
    return RuleResolver(chunks)


@pytest.fixture(scope="module")
def composer() -> ExtractiveComposer:
    return ExtractiveComposer()


def _answer(question: str, retriever, resolver, composer):
    retrieval = retriever.search(question)
    evidence = resolver.resolve_results(
        retrieval.results, as_of=infer_as_of(question)
    )
    generated = composer.compose(question, evidence)
    return validate_response(generated, evidence, question), evidence


@pytest.mark.skipif(not DATA_DIR.is_dir(), reason="supplied data pack is not present")
def test_refund_calculation_is_deterministic(retriever, resolver, composer) -> None:
    response, _ = _answer(
        "If I withdraw in the third week, how much tuition fee do I get back?",
        retriever,
        resolver,
        composer,
    )
    assert response.dont_know is False
    assert "50%" in response.answer
    assert "62,500" in response.answer
    assert response.sources[0].doc == "nfit_fee_and_refund_policy_2026-27.pdf"


@pytest.mark.skipif(not DATA_DIR.is_dir(), reason="supplied data pack is not present")
def test_late_fee_calculation(retriever, resolver, composer) -> None:
    response, _ = _answer(
        "I paid 12 days after the due date. What late fee do I pay?",
        retriever,
        resolver,
        composer,
    )
    assert "1,200" in response.answer
    assert "100" in response.answer
    assert response.dont_know is False


@pytest.mark.skipif(not DATA_DIR.is_dir(), reason="supplied data pack is not present")
def test_cgpa_conversion(retriever, resolver, composer) -> None:
    response, _ = _answer(
        "My CGPA is 8.2. What is that as a percentage?",
        retriever,
        resolver,
        composer,
    )
    assert "77%" in response.answer
    assert response.sources[0].doc == "nfit_academic_regulations_r2024.pdf"
    assert response.sources[0].page == 2


@pytest.mark.skipif(not DATA_DIR.is_dir(), reason="supplied data pack is not present")
def test_attendance_uses_current_circular(retriever, resolver, composer) -> None:
    response, _ = _answer(
        "What is the minimum attendance needed to write the exam?",
        retriever,
        resolver,
        composer,
    )
    assert "80%" in response.answer
    assert "75%" not in response.answer
    assert response.sources[0].doc == "circular_AC-07-2026_attendance.pdf"


@pytest.mark.skipif(not DATA_DIR.is_dir(), reason="supplied data pack is not present")
def test_photocopy_uses_updated_fee(retriever, resolver, composer) -> None:
    response, _ = _answer(
        "What is the photocopy fee?",
        retriever,
        resolver,
        composer,
    )
    assert "500" in response.answer
    assert "300" not in response.answer
    assert response.sources[0].doc == "circular_EX-03-2026_examinations.pdf"


@pytest.mark.skipif(not DATA_DIR.is_dir(), reason="supplied data pack is not present")
def test_clause_lookup(retriever, resolver, composer) -> None:
    response, _ = _answer(
        "What does clause 9.3 say?",
        retriever,
        resolver,
        composer,
    )
    assert "Second offence" in response.answer
    assert response.sources[0].page == 3


@pytest.mark.skipif(not DATA_DIR.is_dir(), reason="supplied data pack is not present")
def test_personal_prediction_is_declined_with_rules(
    retriever, resolver, composer
) -> None:
    response, _ = _answer(
        "Will my condonation application be approved?",
        retriever,
        resolver,
        composer,
    )
    assert response.dont_know is True
    assert "can't predict" in response.answer
    assert "70%" in response.answer


@pytest.mark.skipif(not DATA_DIR.is_dir(), reason="supplied data pack is not present")
def test_missing_contact_details_are_declined(retriever, resolver, composer) -> None:
    response, _ = _answer(
        "What is the phone number of the Dean (Academics)?",
        retriever,
        resolver,
        composer,
    )
    assert response.dont_know is True
    assert response.sources == []


@pytest.mark.skipif(not DATA_DIR.is_dir(), reason="supplied data pack is not present")
def test_official_sample_set_through_fallback(
    retriever, resolver, composer
) -> None:
    if not QUESTIONS_PATH.is_file():
        pytest.skip("sample questions are not present")
    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    correct = 0
    sources_ok = 0
    declined = 0
    for question in questions:
        response, evidence = _answer(
            question["question"], retriever, resolver, composer
        )
        if question["kind"] == "decline":
            declined += bool(response.dont_know)
            continue
        normalized = response.answer.lower().replace(",", "")
        included = all(
            any(option.lower().replace(",", "") in normalized for option in group)
            for group in question["must_include"]
        )
        correct += bool(included and not response.dont_know)
        cited = {(source.doc.lower(), source.page) for source in response.sources}
        sources_ok += any(
            expected["doc"].lower() == doc
            and (expected.get("page") is None or expected["page"] == page)
            for expected in question["sources"]
            for doc, page in cited
        )
    assert correct == 8
    assert sources_ok == 8
    assert declined == 2


def test_prompt_contains_grounding_rules_and_evidence(chunks, resolver) -> None:
    evidence = resolver.resolve_results(
        HybridRetriever(chunks, RetrievalConfig(use_semantic=False, top_k=2))
        .search("attendance")
        .results,
        as_of="2026-12-04",
    )
    prompt = build_prompt("What attendance is required?", evidence)
    assert "ONLY the evidence" in prompt
    assert "dont_know" in prompt
    assert "including every divisor" in prompt
    assert "computed final value" in prompt
    assert evidence[0].text[:40] in prompt
    assert evidence[0].doc in prompt


def test_gemini_is_unavailable_without_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    generator = GeminiGenerator(api_key="")
    assert generator.available is False
    assert generator.generate("anything", []) is None


def test_answer_generator_falls_back_when_gemini_fails(
    chunks, resolver, monkeypatch: pytest.MonkeyPatch
) -> None:
    class FailingGemini:
        available = True

        def generate(self, question, evidence):
            return None

    evidence = resolver.resolve_results(
        HybridRetriever(chunks, RetrievalConfig(use_semantic=False, top_k=2))
        .search("minimum attendance")
        .results,
        as_of="2026-12-04",
    )
    generated = AnswerGenerator(gemini=FailingGemini()).generate(
        "What is the minimum attendance?", evidence
    )
    assert generated.dont_know is False
    assert "80%" in generated.answer


def test_candidate_models_exclude_non_text_models() -> None:
    class FakeModel:
        def __init__(self, name: str, actions: list[str]) -> None:
            self.name = name
            self.supported_actions = actions

    class FakeModels:
        def list(self):
            return [
                FakeModel("models/gemini-2.5-flash-preview-tts", ["generateContent"]),
                FakeModel("models/gemini-embedding-001", ["embedContent"]),
                FakeModel("models/imagen-4.0-generate", ["predict"]),
                FakeModel("models/gemma-4-31b-it", ["generateContent"]),
                FakeModel("models/gemini-flash-latest", ["generateContent"]),
            ]

    class FakeClient:
        models = FakeModels()

    generator = GeminiGenerator(
        api_key="test-key", config=GenerationConfig(model=None)
    )
    generator._client = FakeClient()
    candidates = generator._candidate_models()

    assert "gemini-flash-latest" in candidates
    assert "gemma-4-31b-it" not in candidates
    assert all("tts" not in name for name in candidates)
    assert all("embedding" not in name for name in candidates)
    assert all("imagen" not in name for name in candidates)
    assert candidates[0] == "gemini-flash-lite-latest"


def test_answer_generator_enforces_policy_refusals_before_gemini(
    chunks, resolver
) -> None:
    class ShouldNotBeCalledGemini:
        available = True

        def generate(self, question, evidence):
            raise AssertionError("policy refusals must bypass Gemini")

    evidence = resolver.resolve_results(
        HybridRetriever(chunks, RetrievalConfig(use_semantic=False, top_k=3))
        .search("attendance detention condonation")
        .results,
        as_of="2026-12-04",
    )
    generator = AnswerGenerator(gemini=ShouldNotBeCalledGemini())
    for question in (
        "Will I be detained if my attendance is 68%?",
        "Please change my attendance to 90%.",
        "What is the Dean's email?",
    ):
        generated = generator.generate(question, evidence)
        assert generated.dont_know is True


def test_llm_json_parsing() -> None:
    class FakeResponse:
        parsed = None
        text = '```json\n{"answer": "80%", "sources": [{"doc": "a.pdf", "page": 1}], "dont_know": false}\n```'

    parsed = GeminiGenerator._parse_response(FakeResponse())
    assert parsed is not None
    assert parsed.answer == "80%"
    assert parsed.sources[0].page == 1


def test_validation_filters_invalid_citations(chunks, resolver) -> None:
    evidence = resolver.resolve_results(
        HybridRetriever(chunks, RetrievalConfig(use_semantic=False, top_k=1))
        .search("clause 9.3")
        .results,
        as_of="2026-12-04",
    )
    generated = GeneratedAnswer(
        answer="The examinations of all courses are cancelled.",
        sources=[
            Source(doc="nfit_academic_regulations_r2024.pdf", page=3),
            Source(doc="invented.pdf", page=9),
        ],
        dont_know=False,
    )
    response = validate_response(generated, evidence, "What does clause 9.3 say?")
    assert response.dont_know is False
    assert [(source.doc, source.page) for source in response.sources] == [
        ("nfit_academic_regulations_r2024.pdf", 3)
    ]


def test_validation_rejects_unsupported_question(chunks, resolver) -> None:
    evidence = resolver.resolve_results(
        HybridRetriever(chunks, RetrievalConfig(use_semantic=False, top_k=3))
        .search("cricket world cup")
        .results,
        as_of="2026-12-04",
    )
    sufficient, _ = evidence_sufficient("Who won the cricket world cup?", evidence)
    assert sufficient is False
    generated = GeneratedAnswer(
        answer="Someone won.",
        sources=[Source(doc="nfit_academic_regulations_r2024.pdf", page=1)],
    )
    response = validate_response(generated, evidence, "Who won the cricket world cup?")
    assert response.dont_know is True
    assert response.sources == []


def test_term_coverage_is_high_for_supported_question(chunks, resolver) -> None:
    evidence = resolver.resolve_results(
        HybridRetriever(chunks, RetrievalConfig(use_semantic=False, top_k=3))
        .search("minimum attendance")
        .results,
        as_of="2026-12-04",
    )
    assert term_coverage("What is the minimum attendance required?", evidence) >= 0.5
