# Evaluation Experiments

All measurements below were run on 4 December 2026 with Python 3.13.13 and the
official, unmodified `data/score.py`. The source pack was verified byte-for-byte
against `campus_capstone_pack.zip` (all seven files identical, including
`score.py` and `sample_questions.json`).

Two evaluation sets are used:

* **Official sample** - the 10 supplied questions in
  `data/questions/sample_questions.json`, scored by `data/score.py`.
* **Independent set** - 20 questions in `eval/test_set.json` (17 answerable,
  3 refusals) covering normal questions, clause lookups, table calculations,
  updated circulars, a historical rule, and out-of-scope/prediction/record-change
  refusals.

The deterministic extractive fallback is used for every measurement so the
numbers are reproducible without an API key. Gemini generation is implemented
and tested separately; it is not part of these ablation numbers.

## Summary

| Condition | Independent answers | Source accuracy | Abstentions | Recall@3 | Official score |
|---|---:|---:|---:|---:|---:|
| **Baseline** (lexical, `top_k=6`, resolver, query expansion) | **100.0%** (17/17) | **100.0%** | **100.0%** (3/3) | **100.0%** | **50.0/50** |
| Retrieval depth reduced to `top_k=3` | 88.2% (15/17) | 100.0% | 100.0% | 100.0% | 46.2/50 |
| Circular resolver disabled | 76.5% (13/17) | 76.5% | 100.0% | 100.0% | 45.0/50 |
| Query expansion disabled | 94.1% (16/17) | 100.0% | 100.0% | 100.0% | 46.2/50 |
| Hybrid semantic retrieval (vs lexical baseline) | 100.0% (17/17) | 100.0% | 100.0% | 100.0% | 50.0/50 |

Baseline official breakdown: answers 30.0/30, sources 10.0/10, refusals
10.0/10.

## Experiment 1 - Retrieval depth

**Question:** Does retrieving more than three chunks matter when circular
replacements and table lookups must be combined?

**Before:** `--top-k 3`. **After:** `--top-k 6` (the default).

| Metric | `top_k=3` | `top_k=6` |
|---|---:|---:|
| Independent answer accuracy | 88.2% (15/17) | 100.0% (17/17) |
| Source accuracy | 100.0% | 100.0% |
| Official score | 46.2/50 | 50.0/50 |

Failures at `top_k=3`:

* **E02 / S01 (refund calculation):** the fee table fell outside the top three
  chunks, so the refund percentage was returned without the tuition amount
  (for example, "The refund is 25% in week 5 or week 6" instead of the rupee
  amount).
* **E19 (historical attendance):** after future-dated circular chunks were
  filtered out, the older clause 3.1 was no longer in the candidate list. The
  fallback matched the on-duty 10% sentence in clause 3.6 and answered "10%"
  instead of the required 75%.

**Conclusion:** six chunks are needed to keep the original clause and the
supporting fee table available after date filtering. The default remains
`top_k=6`.

## Experiment 2 - Effective-date circular resolver

**Question:** Does resolving circular replacements and effective dates change
answers compared with using raw retrieved chunks?

**Before:** `--no-resolver` (raw chunks, no replacement or date logic).
**After:** the normal resolver.

| Metric | No resolver | Resolver |
|---|---:|---:|
| Independent answer accuracy | 76.5% (13/17) | 100.0% (17/17) |
| Source accuracy | 76.5% | 100.0% |
| Official score | 45.0/50 | 50.0/50 |

Failures before:

* **E05:** answered the superseded re-evaluation fee of Rs 750 within 5 working
  days instead of the circular's Rs 1,000 within 7 working days.
* **E15:** answered the superseded condonation rule (65%-75% attendance,
  7 days, Rs 500) instead of the circular's 70%-80% rule, 5-working-day
  deadline, and Rs 1,000 fee.
* **E20 / S03:** answered the superseded photocopy fee of Rs 300 within 5
  working days instead of Rs 500 within 7 working days.
* **E19:** answered the current 80% attendance rule for a question explicitly
  asking about 2025; the correct historical rule is 75%.

**Conclusion:** the resolver is essential for both precedence (new circular
over old clause) and temporal correctness (a future circular must not answer a
historical question). It improves independent answer accuracy by 23.5 points
and the official score by 5.0 points. The current values and effective dates
come from the document wording, not hardcoded question-to-answer mappings.

## Experiment 3 - Query expansion

**Question:** Do generic vocabulary hints improve retrieval when the student's
words differ from the document's words?

**Before:** `--no-synonyms`. **After:** normal query expansion.

| Metric | No expansion | Expansion |
|---|---:|---:|
| Independent answer accuracy | 94.1% (16/17) | 100.0% (17/17) |
| Source accuracy | 100.0% | 100.0% |
| Official score | 46.2/50 | 50.0/50 |

Failures before:

* **E02 / S01:** the question asks how much tuition fee is *returned*. Without
  expansion, the fee-table chunk was not linked to the refund clause, so the
  answer gave the refund percentage but could not compute the rupee amount.

**Conclusion:** expansion links paraphrases and table context (for example
"returned" to refund, "exam" to examination, "seat" to hall/seating) without
adding document facts. It improves the independent set by 5.9 points and the
official score by 3.8 points.

## Experiment 4 - Hybrid semantic retrieval

**Question:** Does the sentence-embedding signal improve this small corpus over
lexical TF-IDF alone?

**Before:** `--no-semantic`. **After:** hybrid lexical + semantic retrieval.

| Metric | Lexical only | Hybrid semantic |
|---|---:|---:|
| Independent answer accuracy | 100.0% (17/17) | 100.0% (17/17) |
| Source accuracy | 100.0% | 100.0% |
| Official score | 50.0/50 | 50.0/50 |

This is a **null result** on the current test set: both configurations answer
every question correctly. Semantic retrieval remains available because it
improves paraphrase recall beyond the small evaluation set, but it adds model
startup latency and a local dependency. The lexical path is therefore kept as a
fully functional, deterministic fallback, and CI can run without downloading
the embedding model.

## Reproduction

```powershell
# Baseline: lexical, deterministic fallback, top_k=6
python eval/evaluate.py --no-semantic --deterministic `
  --output eval/results/experiment_baseline.json

# Experiment 1: shallow retrieval
python eval/evaluate.py --no-semantic --deterministic --top-k 3 `
  --output eval/results/experiment_topk3.json

# Experiment 2: no circular resolution
python eval/evaluate.py --no-semantic --deterministic --no-resolver `
  --output eval/results/experiment_no_resolver.json

# Experiment 3: no query expansion
python eval/evaluate.py --no-semantic --deterministic --no-synonyms `
  --output eval/results/experiment_no_synonyms.json

# Experiment 4: hybrid semantic retrieval
python eval/evaluate.py --deterministic `
  --output eval/results/experiment_semantic.json
```

The `eval/results/` directory is generated and git-ignored; the commands above
recreate every number in this document.

## Threats to validity

* The independent set has 20 questions and the official set has 10, so a single
  failure moves the percentage by several points.
* These ablations measure the deterministic fallback. Live Gemini quality is
  not measured here and requires a `GEMINI_API_KEY`.
* The experiments isolate components; they are not an exhaustive
  hyperparameter search.
* The corpus is intentionally tiny (four PDFs), so lexical retrieval is already
  strong. Semantic retrieval may help more on a larger document collection.
