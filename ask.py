"""Single-question terminal interface.

Usage:
    python ask.py "What is the minimum attendance?"
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys

from helpdesk.pipeline import ask


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Ask the NFIT Campus Student Help Desk a question."
    )
    parser.add_argument(
        "question",
        nargs="*",
        help="Student question, quoted as one argument or written as words.",
    )
    args = parser.parse_args(argv)
    question = " ".join(args.question).strip()
    if not question:
        parser.error("a question is required")

    logging.basicConfig(
        level=os.getenv("HELPDESK_LOG_LEVEL", "WARNING").upper(),
        format="%(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )
    try:
        response = ask(question)
    except Exception as exc:
        logging.getLogger(__name__).error("Help desk failed: %s", exc)
        response = {
            "answer": (
                "I don't know. The help desk could not load the supplied "
                "documents or answer right now."
            ),
            "sources": [],
            "dont_know": True,
        }

    print(json.dumps(response, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
