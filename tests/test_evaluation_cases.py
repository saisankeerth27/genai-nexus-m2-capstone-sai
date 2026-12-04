"""Regression tests for the independent evaluation cases."""

from __future__ import annotations

from pathlib import Path

import pytest

from helpdesk.pipeline import HelpDeskPipeline
from helpdesk.retrieval import RetrievalConfig

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "documents"


@pytest.fixture(scope="module")
def pipeline() -> HelpDeskPipeline:
    if not DATA_DIR.is_dir():
        pytest.skip("supplied data pack is not present")
    return HelpDeskPipeline(
        data_dir=DATA_DIR,
        retrieval_config=RetrievalConfig(use_semantic=False, top_k=6),
    )


def test_attendance_percentage_question_uses_circular(pipeline: HelpDeskPipeline) -> None:
    response = pipeline.ask(
        "What attendance percentage does the 2026 circular require?"
    )
    assert response["dont_know"] is False
    assert "80%" in response["answer"]
    assert response["sources"] == [
        {"doc": "circular_AC-07-2026_attendance.pdf", "page": 1}
    ]


def test_caution_deposit_amount_from_fee_table(pipeline: HelpDeskPipeline) -> None:
    response = pipeline.ask("How much is the caution deposit?")
    assert response["dont_know"] is False
    assert "10,000" in response["answer"]
    assert response["sources"] == [
        {"doc": "nfit_fee_and_refund_policy_2026-27.pdf", "page": 1}
    ]


def test_exam_hall_arrival_time(pipeline: HelpDeskPipeline) -> None:
    response = pipeline.ask("How early should I reach my exam seat?")
    assert response["dont_know"] is False
    assert "15 minutes" in response["answer"]
    assert response["sources"] == [
        {"doc": "circular_EX-03-2026_examinations.pdf", "page": 1}
    ]


def test_first_class_cgpa_threshold(pipeline: HelpDeskPipeline) -> None:
    response = pipeline.ask("What CGPA is needed for First Class?")
    assert response["dont_know"] is False
    assert "6.50" in response["answer"]
    assert "8.50" not in response["answer"]
    assert response["sources"] == [
        {"doc": "nfit_academic_regulations_r2024.pdf", "page": 3}
    ]


def test_historical_attendance_uses_older_rule(pipeline: HelpDeskPipeline) -> None:
    response = pipeline.ask("What was the minimum attendance rule in 2025?")
    assert response["dont_know"] is False
    assert "75%" in response["answer"]
    assert "80%" not in response["answer"]
    assert response["sources"] == [
        {"doc": "nfit_academic_regulations_r2024.pdf", "page": 1}
    ]


def test_supplementary_fee_is_not_regular_exam_fee(pipeline: HelpDeskPipeline) -> None:
    response = pipeline.ask("What is the supplementary examination fee?")
    assert response["dont_know"] is False
    assert "1,200" in response["answer"]
    assert "2,500" not in response["answer"]
    assert response["sources"] == [
        {"doc": "nfit_academic_regulations_r2024.pdf", "page": 2}
    ]
