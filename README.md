# Campus Student Help Desk — NFIT

A terminal-based, document-grounded AI help desk for **Northfield Institute of
Technology (NFIT)**. Students ask natural-language questions about academic
regulations, fees, refunds, attendance, and examinations. Every answer is
retrieved from the four supplied institute PDFs and cited by document file name
and PDF page. If the documents do not support an answer, the help desk declines
instead of guessing.

The public contract is one function:

```python
from helpdesk import ask

result = ask("What is the minimum attendance required for examinations?")
```

```json
{
  "answer": "At least 80% attendance in each course is required to write the end-semester examination of that course.",
  "sources": [{"doc": "circular_AC-07-2026_attendance.pdf", "page": 1}],
  "dont_know": false
}
```

## Results at a glance

| Check | Result |
|---|---|
| Official sample (`data/score.py`, 10 questions) | **50.0 / 50** |
| Official answer accuracy | **30.0 / 30** |
| Official source accuracy | **10.0 / 10** |
| Official refusal accuracy | **10.0 / 10** |
| Independent evaluation (20 questions) | **100%** answers, sources, abstentions, Recall@3 |
| Live Gemini run, official sample | **50.0 / 50** (verified with a local key) |
| Test suite | **115 passed, 1 skipped** (semantic test gated) |
| Web search / hardcoded answers | **None** |

The supplied pack was verified byte-for-byte against
`campus_capstone_pack.zip`; `data/score.py` is the official, unmodified scorer.

## What it does

- Answers questions from the supplied regulations, fee policy, and two
  circulars only.
- Cites the exact document and PDF page for every answer.
- Resolves circular replacements and effective dates, so the current rule wins
  while historical questions still see the older rule.
- Keeps tables whole, so refund percentages and fee amounts can be combined
  correctly.
- Performs document-grounded arithmetic (refund amounts, late fees, CGPA
  conversion).
- Refuses out-of-scope questions, requests to change records, and requests to
  predict individual decisions.
- Works without an API key through a deterministic extractive fallback, and
  uses Gemini for natural-language generation when a key is configured.

## Architecture

```text
Student question
      |
      v
ask.py / run_questions.py / helpdesk.ask()
      |
      v
+-------------------+     +----------------------+     +-------------------+
| PDF ingestion     | --> | Clause/table/circular| --> | Hybrid retrieval  |
| (PyMuPDF, pages,  |     | chunking             |     | TF-IDF + optional |
| dates, metadata)  |     | (whole tables)       |     | MiniLM embeddings |
+-------------------+     +----------------------+     +-------------------+
                                                               |
                                                               v
+-------------------+     +----------------------+     +-------------------+
| Validated response| <-- | Citation + evidence  | <-- | Rule resolver     |
| {answer, sources, |     | validation           |     | circular replace- |
|  dont_know}       |     | (refuse if unsupported|    | ments + dates     |
+-------------------+     +----------------------+     +-------------------+
                                      ^
                                      |
                           +----------+-----------+
                           | Gemini generation    |
                           | or extractive        |
                           | fallback composer    |
                           +----------------------+
```

### Pipeline stages

1. **Ingestion** (`helpdesk/ingestion.py`) — extracts text page by page with
   PyMuPDF, preserves page numbers, and records document titles, dates, and
   document types.
2. **Chunking** (`helpdesk/chunking.py`) — splits regulations into clauses and
   keeps each fee/refund table whole. Circular items retain their replacement
   wording and effective dates.
3. **Retrieval** (`helpdesk/retrieval.py`) — hybrid word + character TF-IDF
   retrieval, optional Sentence-Transformers embeddings, exact clause/section
   bonuses, and generic query expansion. Lexical retrieval is a complete
   fallback if the embedding model is unavailable.
4. **Rule resolution** (`helpdesk/rule_resolver.py`) — parses replacement
   relationships from the circular wording (for example “replaces clause 3.1”),
   applies effective dates, reconstructs partial replacements, and filters out
   rules that did not yet apply to a historical question.
5. **Generation** (`helpdesk/generation.py`, `helpdesk/composer.py`) — Gemini is
   asked for structured JSON with citations. If Gemini is unavailable, fails,
   or returns unusable output, a deterministic extractive composer builds the
   answer from retrieved evidence and performs arithmetic in Python.
6. **Validation** (`helpdesk/validation.py`) — checks evidence sufficiency,
   filters citations to documents/pages actually retrieved, rejects unsupported
   answers, and returns the exact public response structure.

## Repository layout

```text
helpdesk/
    __init__.py          package-level ask() entry point
    ingestion.py         page-aware PDF extraction and metadata
    chunking.py          clause, table, and circular chunking
    retrieval.py         hybrid lexical/semantic retrieval
    rule_resolver.py     circular replacements and effective dates
    composer.py          deterministic evidence-only answer composition
    generation.py        Gemini generation and fallback orchestration
    validation.py        evidence sufficiency and citation validation
    models.py            response models
    pipeline.py          central ask(question) pipeline
ask.py                   single-question terminal interface
run_questions.py         batch question runner
eval/
    test_set.json        independent 20-question evaluation set
    evaluate.py          official + independent evaluator
    experiments.md       measured ablation experiments
data/                    supplied pack (local only, git-ignored)
tests/                   pytest suite
```

## Requirements

- Python 3.10 or newer (tested with Python 3.13.13)
- The supplied `campus_capstone_pack.zip` data pack
- Optional: a Google Gemini API key for live generation
- Optional: a local Sentence-Transformers model cache for semantic retrieval

Pinned dependencies are in `requirements.txt`:

```text
pymupdf==1.28.2
google-genai==2.21.0
python-dotenv==1.2.4
scikit-learn==1.6.1
sentence-transformers==5.6.0
numpy==2.5.1
pydantic==2.13.5
pytest==9.1.1
```

## Install

PowerShell (Windows):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

macOS/Linux:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` and set `GEMINI_API_KEY` if you want Gemini generation. The
application still works without a key by using the deterministic fallback.

### Place the data pack

Extract `campus_capstone_pack.zip` so the project contains:

```text
data/
    README.md
    score.py
    documents/
        nfit_academic_regulations_r2024.pdf
        nfit_fee_and_refund_policy_2026-27.pdf
        circular_AC-07-2026_attendance.pdf
        circular_EX-03-2026_examinations.pdf
    questions/
        sample_questions.json
```

`data/`, `.env`, generated results, and the semantic model cache are ignored by
Git and must not be committed.

## Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | unset | Enables Gemini generation. Without it, the deterministic fallback runs. |
| `GEMINI_MODEL` | auto-discovered | Preferred Gemini model; current text models are tried first, non-text models are skipped, and failures fall back safely. |
| `GEMINI_TEMPERATURE` | `0.1` | Generation temperature. |
| `GEMINI_MAX_OUTPUT_TOKENS` | `1200` | Maximum generated answer length. |
| `HELPDESK_DATA_DIR` | `data/documents` | Directory containing the four PDFs. |
| `HELPDESK_USE_SEMANTIC` | `1` | Set to `0` for lexical-only retrieval. |
| `HELPDESK_TOP_K` | `6` | Number of retrieved evidence chunks. |
| `HELPDESK_TFIDF_WEIGHT` | `0.55` | Hybrid retrieval lexical weight. |
| `HELPDESK_SEMANTIC_WEIGHT` | `0.35` | Hybrid retrieval semantic weight. |
| `HELPDESK_EXACT_CLAUSE_BONUS` | `0.45` | Ranking bonus for an exact clause/section reference. |
| `HELPDESK_EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Semantic embedding model. |
| `HELPDESK_EMBEDDING_CACHE` | `.cache/sentence_transformers` | Local model cache. |
| `HELPDESK_LOG_LEVEL` | `WARNING` | Logging level for the CLI. |

## Usage

### Single question

```powershell
python ask.py "What is the minimum attendance required for examinations?"
```

The command prints JSON only on stdout; logs go to stderr.

### Batch questions

```powershell
python run_questions.py data/questions/sample_questions.json results.json
```

The input is a JSON list of objects with `id` and `question`. The output is a
JSON list with the same `id` and `question`, plus `answer`, `sources`, and
`dont_know`.

### Official scorer

```powershell
python run_questions.py data/questions/sample_questions.json results.json
python data/score.py data/questions/sample_questions.json results.json
```

Observed result:

```text
correct answers (30): 30.0
right sources (10): 10.0
knows when to say no (10): 10.0
total (50): 50.0
```

With `GEMINI_API_KEY` set, `run_questions.py` uses live Gemini and any
temporary API failure falls back to the deterministic composer. Without a key,
it uses the deterministic fallback for every question.

### Programmatic API

```python
from helpdesk import ask

response = ask("How much does a photocopy of my answer script cost?")
print(response["answer"])
print(response["sources"])
```

You can also use `from helpdesk.pipeline import ask`.

### Tests

```powershell
python -m pytest -q
```

Expected: `115 passed, 1 skipped`. The skipped test is the semantic-retrieval
test, which runs only when the embedding model is available and
`HELPDESK_TEST_SEMANTIC=1` is set. The suite is offline by default even when
`.env` contains a live key; set `HELPDESK_TEST_LIVE_GEMINI=1` to opt in to live
Gemini during tests.

### Evaluation

```powershell
# Reproducible lexical baseline (no API key or model download needed)
python eval/evaluate.py --no-semantic --deterministic

# Full hybrid retrieval (downloads the embedding model on first use)
python eval/evaluate.py --deterministic

# Live Gemini generation when GEMINI_API_KEY is configured
python eval/evaluate.py --no-semantic
```

The evaluator reports independent answer accuracy, source accuracy, abstention
accuracy, retrieval Recall@3, and the official score.

## Evaluation results

### Official sample

| Component | Score |
|---|---:|
| Correct answers | 30.0 / 30 |
| Right sources | 10.0 / 10 |
| Knows when to say no | 10.0 / 10 |
| **Total** | **50.0 / 50** |

### Independent set

`eval/test_set.json` contains 20 questions: 17 answerable and 3 refusal cases.
The categories are normal rule questions, clause lookups, table calculations,
updated circulars, a historical rule, prediction refusal, out-of-scope refusal,
and record-change refusal.

| Metric | Result |
|---|---:|
| Answer accuracy | 100.0% (17/17) |
| Source accuracy | 100.0% (17/17) |
| Abstention accuracy | 100.0% (3/3) |
| Retrieval Recall@3 | 100.0% (17/17) |

### Experiments

Four genuine ablations are documented in [`eval/experiments.md`](eval/experiments.md):

| Condition | Independent answers | Official score |
|---|---:|---:|
| Baseline (lexical, `top_k=6`, resolver, query expansion) | 100.0% | 50.0/50 |
| `top_k=3` | 88.2% | 46.2/50 |
| Circular resolver disabled | 76.5% | 45.0/50 |
| Query expansion disabled | 94.1% | 46.2/50 |
| Hybrid semantic retrieval | 100.0% | 50.0/50 |

The ablations show that retrieval depth, circular resolution, and query
expansion each contribute measurable accuracy. Semantic retrieval is a null
result on this small corpus: it is retained for paraphrase robustness, while
the lexical path remains a complete deterministic fallback.

## Demo

Real terminal output with the supplied pack:

```text
$ python ask.py "What is the minimum attendance required for examinations?"
{
  "answer": "At least 80% attendance in each course is required to write the end-semester examination of that course.",
  "sources": [
    {
      "doc": "circular_AC-07-2026_attendance.pdf",
      "page": 1
    }
  ],
  "dont_know": false
}

$ python ask.py "What is the photocopy fee?"
{
  "answer": "A photocopy of an answer script costs Rs 500 per course. Apply online on the examination portal within 7 working days of the publication of results; counter applications are not accepted.",
  "sources": [
    {
      "doc": "circular_EX-03-2026_examinations.pdf",
      "page": 1
    }
  ],
  "dont_know": false
}

$ python ask.py "What was the minimum attendance rule in 2025?"
{
  "answer": "At least 75% attendance in each course is required to write the end-semester examination of that course.",
  "sources": [
    {
      "doc": "nfit_academic_regulations_r2024.pdf",
      "page": 1
    }
  ],
  "dont_know": false
}

$ python ask.py "Will my condonation application be approved?"
{
  "answer": "I can't predict an individual decision or result; that is decided by the institute on your application. The relevant rule is: Condonation. A student whose attendance in a course is 70% or more but below 80% may apply for condonation on medical grounds. The application, with a certificate from a registered medical practitioner, must reach the Head of the Department within 5 working days of the student returning to classes. The condonation fee is Rs 1,000 per course.",
  "sources": [
    {
      "doc": "circular_AC-07-2026_attendance.pdf",
      "page": 1
    }
  ],
  "dont_know": true
}

$ python ask.py "What is the phone number of the Dean (Academics)?"
{
  "answer": "I don't know. The supplied documents do not contain enough information to answer that.",
  "sources": [],
  "dont_know": true
}
```

## Response contract

`ask(question)` returns exactly three keys:

```json
{
  "answer": "the reply in plain words",
  "sources": [{"doc": "document_file_name.pdf", "page": 1}],
  "dont_know": false
}
```

- `sources` contains only documents and pages that were actually retrieved.
- `page` is the PDF page number, starting at 1.
- `dont_know` is `true` for unsupported questions, out-of-scope questions,
  requests to change records, and requests to predict individual decisions.

## Limitations and design decisions

- **Only four supplied PDFs are used.** There is no web search and no external
  knowledge. If the documents do not contain the answer, the help desk declines.
- **Gemini is optional at runtime.** The measured evaluation above uses the
  deterministic fallback so it is reproducible offline. The live Gemini path
  was also verified with a local key: it discovered the models available to the
  account, skipped retired and non-text models, returned grounded JSON with
  citations, and scored **50.0 / 50** on the official sample. Free-tier rate
  limits can cause temporary `429`/`503` responses; the generator rotates
  through the remaining text models and then falls back to the extractive
  composer.
- **The deterministic fallback is extractive, not a second LLM.** It composes
  answers from retrieved sentences and performs arithmetic in Python. This makes
  evaluation reproducible and prevents the fallback from inventing facts.
- **The evaluation sets are small.** The official set has 10 questions and the
  independent set has 20, so one failure moves the percentage by several points.
- **Semantic retrieval is optional.** The first run may download the MiniLM
  model. If the model is unavailable, retrieval degrades gracefully to lexical
  TF-IDF.
- **Historical questions rely on dates in the question.** The resolver
  understands explicit ISO dates, academic years such as `2024-25`, and years
  such as `2025`. Without a date, it applies today's rules.
- **Tables are handled as whole chunks.** Refund and fee arithmetic covers the
  patterns present in this pack; a general-purpose table reasoner is out of
  scope.
- **Contact details are not in the pack.** Questions asking for phone numbers
  or email addresses are declined.
- **PDF text extraction depends on a text layer.** Scanned image-only PDFs would
  need OCR, which is not included.

## Security and privacy

- API keys are loaded from `.env` via `python-dotenv` and are never logged or
  committed.
- `.env`, `data/`, generated results, and the model cache are git-ignored.
- The official scorer `data/score.py` is not modified.
- The application does not use web search or send document text anywhere except
  to the configured Gemini API when live generation is enabled.
- Student questions are processed locally except for the optional Gemini call.

## Viva questions and answers

**1. Why not just ask Gemini directly?**
Because the assignment requires answers to come only from the supplied
documents. Gemini is used as a language generator over retrieved evidence, and
validation rejects answers whose citations are not in the retrieved set. The
deterministic fallback provides a second, evidence-only path.

**2. How do you prevent hallucinated citations?**
The generator is given an evidence block containing only retrieved document
names and pages. Validation builds an allow-list from the retrieved chunks and
drops any citation outside it. If no valid citation remains, the answer is
refused.

**3. How do you know which rule is current?**
Circulars explicitly state which clauses they replace. The resolver parses that
wording, records the circular's effective date, and applies the latest
replacement whose effective date is on or before the question's date.

**4. How do you handle a partial replacement?**
For clause 3.5, the circular replaces only the first sentence. The resolver
keeps the remaining original sentences and records both the circular and the
original regulation as sources.

**5. How does the help desk decide to say “I don't know”?**
Before generation, an evidence-sufficiency check measures how much of the
question's content is covered by the retrieved evidence. Contact-detail
questions, record-change requests, and prediction requests are refused
explicitly. If validation cannot verify a citation, the answer is also refused.

**6. Why is there a deterministic fallback if Gemini is the primary model?**
It makes the system testable and reproducible without an API key, protects
against API outages and malformed model output, and provides a grounded
baseline for evaluation.

**7. Why hybrid retrieval instead of only embeddings?**
The corpus contains exact clause numbers, rupee amounts, percentages, and
table rows. Lexical TF-IDF is strong for those; embeddings help with paraphrase.
Combining them gives both exactness and recall. Lexical-only mode remains
available.

**8. Why keep tables whole?**
Refund and fee questions need a row label and its amount together. Splitting a
table across chunks can separate “tuition fee” from “Rs 1,25,000”, making
correct arithmetic impossible.

**9. How are PDF page numbers preserved?**
Ingestion extracts text page by page and attaches the page number to each
chunk. Citations use that stored page number, not a character offset.

**10. How do historical questions work?**
`infer_as_of` extracts an explicit date, academic year, or year from the
question. The resolver then ignores circulars that took effect later and
returns the older regulation clause. For example, “in 2025” returns the 75%
attendance rule, while a current question returns the 80% circular.

**11. What happens if the Gemini API fails?**
The generator catches the error, tries other available Gemini models, and then
falls back to the extractive composer. The user still receives a grounded
answer or a refusal.

**12. How would you scale this to more documents?**
Add the PDFs to the data directory, keep the page-aware ingestion and chunking
pipeline, and re-index. For a much larger corpus, use a persistent vector store
and a reranker; the validation and citation allow-list stay the same.

**13. What are the main limitations?**
Small evaluation sets, optional live Gemini subject to free-tier rate limits,
optional semantic model download, date inference limited to the patterns in the
questions, and table arithmetic limited to the patterns in this pack.

**14. How did you evaluate the system?**
With the official unmodified `data/score.py` on the 10 supplied questions, plus
an independent 20-question set covering paraphrases, tables, updated rules,
historical rules, and refusals. Four component ablations are documented in
`eval/experiments.md`.

**15. Why are there no hardcoded question-to-answer mappings?**
The code never maps a question string to a canned answer. Answers come from
retrieved document text, and arithmetic is computed from values in the
evidence. The evaluation set is used only for measurement, not for lookup.

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `No documents could be ingested` | The `data/documents` folder is missing or empty. Extract the supplied pack. |
| Semantic model download is slow | Set `HELPDESK_USE_SEMANTIC=0` for lexical-only retrieval. |
| Gemini answers are not used | `GEMINI_API_KEY` is unset or invalid, or a retired model name is pinned in `GEMINI_MODEL`; leave it unset for auto-discovery and check the warning log. |
| Gemini returns `429` or `503` | Free-tier rate limit or temporary model demand; the generator tries other text models and falls back to the extractive composer. |
| `python data/score.py` cannot find results | Run `run_questions.py` first and pass the same results path. |
| Historical question returns the current rule | Include an explicit year, academic year, or ISO date in the question. |

## Data pack verification

The local `data/` pack was compared byte-for-byte with
`campus_capstone_pack.zip`. All seven files were identical, including:

- `README.md`
- `score.py` (official scorer, unmodified)
- the four PDFs
- `questions/sample_questions.json`

The data pack is intentionally excluded from Git because it is supplied course
material, not source code.
