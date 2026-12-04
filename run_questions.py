"""Batch question runner.

Usage:
    python run_questions.py <questions.json> <results.json>

Reads a JSON list of objects with ``id`` and ``question`` fields and writes a
JSON list with the same ids/questions plus the validated answer structure.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

from helpdesk.pipeline import ask


def _load_questions(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list):
        raise ValueError("questions file must contain a JSON list")
    questions: list[dict] = []
    for index, item in enumerate(data, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"question {index} is not an object")
        if "id" not in item or "question" not in item:
            raise ValueError(f"question {index} must contain id and question")
        questions.append(item)
    return questions


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run a JSON question file through the Campus Student Help Desk."
    )
    parser.add_argument("questions", type=Path, help="input questions JSON file")
    parser.add_argument("results", type=Path, help="output results JSON file")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=os.getenv("HELPDESK_LOG_LEVEL", "WARNING").upper(),
        format="%(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )
    logger = logging.getLogger("run_questions")

    try:
        questions = _load_questions(args.questions)
    except Exception as exc:
        logger.error("Could not read questions: %s", exc)
        return 1

    results: list[dict] = []
    failures = 0
    for number, item in enumerate(questions, start=1):
        question = str(item["question"])
        try:
            response = ask(question)
        except Exception:
            logger.exception("Question %s failed", item.get("id"))
            failures += 1
            response = {
                "answer": (
                    "I don't know. The help desk could not answer that question "
                    "from the supplied documents right now."
                ),
                "sources": [],
                "dont_know": True,
            }
        results.append(
            {
                "id": item["id"],
                "question": question,
                "answer": response.get("answer", ""),
                "sources": response.get("sources", []),
                "dont_know": bool(response.get("dont_know", False)),
            }
        )
        logger.info("Processed %d/%d (%s)", number, len(questions), item.get("id"))

    try:
        args.results.parent.mkdir(parents=True, exist_ok=True)
        with args.results.open("w", encoding="utf-8") as handle:
            json.dump(results, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
    except Exception as exc:
        logger.error("Could not write results: %s", exc)
        return 1

    declined = sum(1 for result in results if result["dont_know"])
    print(
        f"Wrote {len(results)} results to {args.results} "
        f"({declined} declined, {failures} failures).",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
