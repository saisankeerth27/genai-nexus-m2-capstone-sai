"""Integration tests for the public pipeline and terminal interfaces."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from helpdesk.pipeline import HelpDeskPipeline
from helpdesk.retrieval import RetrievalConfig

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "documents"


@pytest.fixture(scope="module")
def pipeline() -> HelpDeskPipeline:
    if not DATA_DIR.is_dir():
        pytest.skip("supplied data pack is not present")
    return HelpDeskPipeline(
        data_dir=DATA_DIR,
        retrieval_config=RetrievalConfig(use_semantic=False, top_k=6),
    )


def test_public_contract_and_attendance(pipeline: HelpDeskPipeline) -> None:
    response = pipeline.ask(
        "What is the minimum attendance required for examinations?"
    )
    assert set(response) == {"answer", "sources", "dont_know"}
    assert response["dont_know"] is False
    assert "80%" in response["answer"]
    assert response["sources"] == [
        {"doc": "circular_AC-07-2026_attendance.pdf", "page": 1}
    ]


def test_exact_clause_page_citation(pipeline: HelpDeskPipeline) -> None:
    response = pipeline.ask("What does clause 9.3 say?")
    assert response["dont_know"] is False
    assert "Second offence" in response["answer"]
    assert response["sources"] == [
        {"doc": "nfit_academic_regulations_r2024.pdf", "page": 3}
    ]


def test_empty_question_is_declined(pipeline: HelpDeskPipeline) -> None:
    response = pipeline.ask("   ")
    assert response["dont_know"] is True
    assert response["sources"] == []


def test_unsupported_question_is_declined(pipeline: HelpDeskPipeline) -> None:
    response = pipeline.ask("Who won the cricket world cup in 2023?")
    assert response["dont_know"] is True
    assert response["sources"] == []


def test_personal_prediction_is_declined(pipeline: HelpDeskPipeline) -> None:
    response = pipeline.ask("Will my condonation application be approved?")
    assert response["dont_know"] is True
    assert "predict" in response["answer"].lower()


def test_response_is_json_serialisable(pipeline: HelpDeskPipeline) -> None:
    response = pipeline.ask("What is the photocopy fee?")
    encoded = json.dumps(response)
    assert json.loads(encoded) == response


def test_missing_documents_directory_raises(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError):
        HelpDeskPipeline(data_dir=tmp_path / "missing")


def _cli_env() -> dict[str, str]:
    env = os.environ.copy()
    env["HELPDESK_USE_SEMANTIC"] = "0"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def test_ask_cli() -> None:
    if not DATA_DIR.is_dir():
        pytest.skip("supplied data pack is not present")
    completed = subprocess.run(
        [
            sys.executable,
            "ask.py",
            "What is the minimum attendance?",
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=_cli_env(),
        timeout=180,
    )
    assert completed.returncode == 0, completed.stderr
    payload = json.loads(completed.stdout)
    assert payload["dont_know"] is False
    assert "80%" in payload["answer"]
    assert payload["sources"][0]["doc"] == "circular_AC-07-2026_attendance.pdf"


def test_run_questions_cli(tmp_path: Path) -> None:
    if not DATA_DIR.is_dir():
        pytest.skip("supplied data pack is not present")
    questions_path = tmp_path / "questions.json"
    results_path = tmp_path / "results.json"
    questions = [
        {"id": "T01", "question": "How many credits do I need for my degree?"},
        {"id": "T02", "question": "What is the phone number of the Dean?"},
    ]
    questions_path.write_text(json.dumps(questions), encoding="utf-8")

    completed = subprocess.run(
        [
            sys.executable,
            "run_questions.py",
            str(questions_path),
            str(results_path),
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=_cli_env(),
        timeout=180,
    )
    assert completed.returncode == 0, completed.stderr
    results = json.loads(results_path.read_text(encoding="utf-8"))
    assert [result["id"] for result in results] == ["T01", "T02"]
    assert results[0]["question"] == questions[0]["question"]
    assert results[0]["dont_know"] is False
    assert "160" in results[0]["answer"]
    assert results[1]["dont_know"] is True
    for result in results:
        assert set(result) == {"id", "question", "answer", "sources", "dont_know"}
