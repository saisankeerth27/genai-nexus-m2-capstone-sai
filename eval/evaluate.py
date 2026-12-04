"""Evaluate the help desk against the official samples and an independent set.

Usage:
    python eval/evaluate.py
    python eval/evaluate.py --no-semantic --deterministic
    python eval/evaluate.py --output eval/results/evaluation.json

The official ``data/score.py`` is imported unchanged.  Metrics include answer
accuracy, source accuracy, abstention correctness, and retrieval Recall@3.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from helpdesk.pipeline import HelpDeskPipeline  # noqa: E402
from helpdesk.retrieval import RetrievalConfig  # noqa: E402
from helpdesk.rule_resolver import infer_as_of  # noqa: E402

DEFAULT_TEST_SET = Path(__file__).with_name("test_set.json")
SAMPLE_QUESTIONS = PROJECT_ROOT / "data" / "questions" / "sample_questions.json"
OFFICIAL_SCORE = PROJECT_ROOT / "data" / "score.py"


def normalise(text: str) -> str:
    text = str(text).lower()
    return re.sub(r"(?<=\d),(?=\d)", "", text)


def found(group: list[str], answer: str) -> bool:
    return any(normalise(option) in normalise(answer) for option in group)


def source_ok(expected: list[dict], cited: list[dict]) -> bool:
    for expected_source in expected:
        for citation in cited or []:
            if (
                str(citation.get("doc", "")).strip().lower()
                == expected_source["doc"].lower()
                and (
                    expected_source.get("page") is None
                    or citation.get("page") == expected_source["page"]
                )
            ):
                return True
    return False


def _load_score_module(path: Path):
    spec = importlib.util.spec_from_file_location("official_score", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load scorer at {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _recall_at_3(
    pipeline: HelpDeskPipeline, question: str, expected_sources: list[dict]
) -> bool:
    retrieval = pipeline.retriever.search(question, top_k=3)
    evidence = pipeline.resolver.resolve_results(
        retrieval.results, as_of=infer_as_of(question)
    )
    cited = {
        (source.doc.lower(), source.page)
        for chunk in evidence
        for source in chunk.sources
    }
    for expected in expected_sources:
        for doc, page in cited:
            if doc == expected["doc"].lower() and (
                expected.get("page") is None or page == expected["page"]
            ):
                return True
    return False


def evaluate(
    pipeline: HelpDeskPipeline, test_set: list[dict]
) -> tuple[list[dict], dict[str, Any]]:
    rows: list[dict] = []
    for item in test_set:
        response = pipeline.ask(item["question"])
        row: dict[str, Any] = {
            "id": item["id"],
            "category": item.get("category", ""),
            "question": item["question"],
            "kind": item["kind"],
            "answer": response["answer"],
            "sources": response["sources"],
            "dont_know": response["dont_know"],
        }
        if item["kind"] == "decline":
            row["correct"] = None
            row["source"] = None
            row["declined"] = bool(response["dont_know"])
            row["recall_at_3"] = None
        else:
            row["correct"] = (
                not response["dont_know"]
                and all(
                    found(group, response["answer"])
                    for group in item.get("must_include", [])
                )
            )
            row["source"] = source_ok(item.get("sources", []), response["sources"])
            row["declined"] = None
            row["recall_at_3"] = _recall_at_3(
                pipeline, item["question"], item.get("sources", [])
            )
        rows.append(row)

    document_rows = [row for row in rows if row["kind"] != "decline"]
    decline_rows = [row for row in rows if row["kind"] == "decline"]

    def share(key: str, subset: list[dict]) -> float:
        values = [row[key] for row in subset if row[key] is not None]
        return sum(values) / len(values) if values else 0.0

    metrics = {
        "questions": len(rows),
        "answer_accuracy": share("correct", document_rows),
        "source_accuracy": share("source", document_rows),
        "abstention_accuracy": share("declined", decline_rows),
        "recall_at_3": share("recall_at_3", document_rows),
        "correct_answers": sum(row["correct"] is True for row in document_rows),
        "answerable_questions": len(document_rows),
        "correct_abstentions": sum(row["declined"] is True for row in decline_rows),
        "decline_questions": len(decline_rows),
    }
    return rows, metrics


def official_score(
    pipeline: HelpDeskPipeline, sample_path: Path, score_path: Path
) -> dict[str, Any] | None:
    if not sample_path.is_file() or not score_path.is_file():
        return None
    questions = json.loads(sample_path.read_text(encoding="utf-8"))
    results = []
    for question in questions:
        response = pipeline.ask(question["question"])
        results.append(
            {
                "id": question["id"],
                "question": question["question"],
                "answer": response["answer"],
                "sources": response["sources"],
                "dont_know": response["dont_know"],
            }
        )
    scorer = _load_score_module(score_path)
    rows, points = scorer.score(questions, results)
    return {"rows": rows, "points": points}


def _build_pipeline(args: argparse.Namespace) -> HelpDeskPipeline:
    if args.no_synonyms:
        from helpdesk import retrieval as retrieval_module

        retrieval_module._SYNONYMS.clear()

    config = RetrievalConfig(
        tfidf_weight=args.tfidf_weight,
        semantic_weight=args.semantic_weight,
        top_k=args.top_k,
        use_semantic=not args.no_semantic,
    )
    pipeline = HelpDeskPipeline(retrieval_config=config)
    if args.deterministic:
        pipeline.generator.gemini.available = False
        pipeline.generator.gemini._client = None
    if args.no_resolver:
        def _passthrough(results, as_of=None):
            evidence = []
            for item in results:
                chunk = getattr(item, "chunk", item)
                if not hasattr(chunk, "chunk_id"):
                    continue
                evidence.append(pipeline.resolver._from_chunk(chunk))
            return evidence

        pipeline.resolver.resolve_results = _passthrough
    return pipeline


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate the Campus Student Help Desk.")
    parser.add_argument("--test-set", type=Path, default=DEFAULT_TEST_SET)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--no-semantic", action="store_true")
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--tfidf-weight", type=float, default=0.55)
    parser.add_argument("--semantic-weight", type=float, default=0.35)
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--no-synonyms", action="store_true")
    parser.add_argument("--no-resolver", action="store_true")
    parser.add_argument("--skip-official", action="store_true")
    args = parser.parse_args(argv)

    test_set = json.loads(args.test_set.read_text(encoding="utf-8"))
    pipeline = _build_pipeline(args)
    rows, metrics = evaluate(pipeline, test_set)

    print(f"{'ID':5} {'category':22} {'correct':8} {'source':8} {'recall@3':8} {'declined':8}")
    for row in rows:
        print(
            f"{row['id']:5} {row['category'][:22]:22} "
            f"{str(row['correct']):8} {str(row['source']):8} "
            f"{str(row['recall_at_3']):8} {str(row['declined']):8}"
        )

    print("\nIndependent test set")
    print(f"  answer accuracy     : {metrics['answer_accuracy']:.1%} "
          f"({metrics['correct_answers']}/{metrics['answerable_questions']})")
    print(f"  source accuracy     : {metrics['source_accuracy']:.1%}")
    print(f"  abstention accuracy : {metrics['abstention_accuracy']:.1%} "
          f"({metrics['correct_abstentions']}/{metrics['decline_questions']})")
    print(f"  retrieval Recall@3  : {metrics['recall_at_3']:.1%}")

    official = None
    if not args.skip_official:
        official = official_score(pipeline, SAMPLE_QUESTIONS, OFFICIAL_SCORE)
        if official is None:
            print("  official score      : unavailable (data pack not present)")
        else:
            points = official["points"]
            print(
                f"  official score      : {points['total (50)']:.1f}/50 "
                f"(answers {points['correct answers (30)']:.1f}/30, "
                f"sources {points['right sources (10)']:.1f}/10, "
                f"refusals {points['knows when to say no (10)']:.1f}/10)"
            )

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "metrics": metrics,
            "rows": rows,
            "official": official,
            "config": {
                "tfidf_weight": args.tfidf_weight,
                "semantic_weight": args.semantic_weight,
                "top_k": args.top_k,
                "semantic": not args.no_semantic,
                "deterministic": args.deterministic,
                "synonyms": not args.no_synonyms,
                "resolver": not args.no_resolver,
            },
        }
        args.output.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"\nWrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
