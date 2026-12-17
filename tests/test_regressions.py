"""Regression tests for paraphrases, overrides, and out-of-scope refusals."""

from __future__ import annotations

from pathlib import Path

import pytest

from helpdesk.pipeline import HelpDeskPipeline
from helpdesk.retrieval import RetrievalConfig

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "documents"


@pytest.fixture(scope="module")
def pipeline() -> HelpDeskPipeline:
    if not DATA_DIR.is_dir():
        pytest.skip("supplied data pack is not present")
    return HelpDeskPipeline(
        data_dir=DATA_DIR,
        retrieval_config=RetrievalConfig(use_semantic=False, top_k=6),
    )


def _has_doc(response: dict, doc_prefix: str) -> bool:
    return any(
        source["doc"].startswith(doc_prefix) for source in response["sources"]
    )


def test_env_example_leaves_api_key_blank() -> None:
    text = (ROOT / ".env.example").read_text(encoding="utf-8")
    assert "GEMINI_API_KEY=\n" in text.replace("\r\n", "\n")
    assert "GEMINI_API_KEY=your_" not in text


@pytest.mark.parametrize(
    "question, expected",
    [
        ("Can I bring my phone into the exam hall?", "malpractice"),
        ("What happens if I am caught copying for the first time?", "First offence"),
        ("What if I use a smartwatch in the exam?", "malpractice"),
        ("What if someone writes the exam for me?", "expelled"),
    ],
)
def test_malpractice_scenarios(
    pipeline: HelpDeskPipeline, question: str, expected: str
) -> None:
    response = pipeline.ask(question)
    assert response["dont_know"] is False
    assert expected.lower() in response["answer"].lower()
    assert _has_doc(response, "nfit_academic_regulations")


@pytest.mark.parametrize(
    "question, expected, doc_prefix",
    [
        ("What is the fee to challenge my marks?", "1,000", "circular_EX"),
        ("When are the odd semester fees due?", "10 July 2026", "nfit_fee"),
        ("When do classes start for odd semester 2026-27?", "20 July 2026", "nfit_fee"),
        ("When are supplementary exams held?", "June", "nfit_academic"),
        ("What is the maximum time to complete B.Tech?", "6 years", "nfit_academic"),
        ("What CGPA is required for the degree?", "5.00", "nfit_academic"),
        ("What grade do I get with 85 marks?", "A+", "nfit_academic"),
        ("What are the grade points for an A grade?", "8 grade points", "nfit_academic"),
        (
            "What is the attendance requirement for on-duty events?",
            "10%",
            "nfit_academic",
        ),
        (
            "What happens if I don't claim my caution deposit for 2 years?",
            "welfare fund",
            "nfit_fee",
        ),
        ("When can I download hall tickets?", "1 December 2026", "circular_EX"),
        ("How is SGPA calculated?", "divided", "nfit_academic"),
        ("How late can I enter the exam hall?", "30 minutes", "circular_EX"),
        ("What does W mean on the grade card?", "withdrawn", "nfit_academic"),
        ("What is the passing marks in ESE?", "24", "nfit_academic"),
        ("How many credits minimum per semester?", "16", "nfit_academic"),
        (
            "What are the departments and their codes?",
            "Computer Science",
            "nfit_academic",
        ),
        ("When must I register for courses?", "first week", "nfit_academic"),
    ],
)
def test_paraphrase_answers_are_grounded(
    pipeline: HelpDeskPipeline,
    question: str,
    expected: str,
    doc_prefix: str,
) -> None:
    response = pipeline.ask(question)
    assert response["dont_know"] is False
    assert expected.lower() in response["answer"].lower()
    assert _has_doc(response, doc_prefix)


@pytest.mark.parametrize("clause", ["3.1", "7.2", "7.3", "9.3"])
def test_bare_clause_numbers_resolve_current_rule(
    pipeline: HelpDeskPipeline, clause: str
) -> None:
    response = pipeline.ask(clause)
    assert response["dont_know"] is False
    assert response["sources"]


def test_clause_72_reflects_replacement_circular(pipeline: HelpDeskPipeline) -> None:
    response = pipeline.ask("What does clause 7.2 say?")
    assert response["dont_know"] is False
    assert "500" in response["answer"]
    assert "300" not in response["answer"]
    assert _has_doc(response, "circular_EX")


def test_historical_wording_before_circular_uses_older_rule(
    pipeline: HelpDeskPipeline,
) -> None:
    response = pipeline.ask(
        "What was the condonation range before the 2026 circular?"
    )
    assert response["dont_know"] is False
    assert "65%" in response["answer"]
    assert "75%" in response["answer"]
    assert "70%" not in response["answer"]
    assert _has_doc(response, "nfit_academic_regulations")


@pytest.mark.parametrize(
    "question",
    [
        "What is the hostel mess menu?",
        "How much is the library fine?",
        "What is the library timing?",
        "What is the placement salary?",
        "Who is the Dean of Academics?",
        "What is the Dean's email?",
        "Can I bring my own calculator?",
        "What is the procedure to get a duplicate ID card?",
        "Please update my marks to 90.",
        "Can you change my grade to A?",
    ],
)
def test_out_of_scope_and_record_changes_are_declined(
    pipeline: HelpDeskPipeline, question: str
) -> None:
    response = pipeline.ask(question)
    assert response["dont_know"] is True
    assert response["sources"] == []
