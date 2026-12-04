# Campus Student Help Desk

A terminal-based, document-grounded AI help desk for **Northfield Institute of
Technology (NFIT)**. Students ask natural-language questions about academic
regulations, fees, refunds, attendance, and examinations. Every answer is
retrieved from the supplied institute documents and cited by document name and
PDF page. When the documents do not support an answer, the help desk declines
instead of guessing.

> This repository is an individual academic capstone project. The `data/`
> directory contains the supplied, non-public document pack and is excluded
> from version control.

## Status

Project scaffolding, secure repository configuration, and the local data pack
are in place. The retrieval, generation, validation, and evaluation layers are
being developed incrementally.

## Requirements

- Python 3.10 or newer
- A Google Gemini API key (free tier supported)

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
# Edit .env and set GEMINI_API_KEY
```

The supplied document pack is extracted locally to `data/`:

```text
data/
    documents/
    questions/
    score.py
    README.md
```

`data/`, `.env`, and generated results are ignored by Git.

## Usage

Once the pipeline is complete:

```powershell
python ask.py "What is the minimum attendance required for examinations?"
python run_questions.py data/questions/sample_questions.json results.json
python data/score.py data/questions/sample_questions.json results.json
```

## Response contract

```json
{
  "answer": "The reply in plain words",
  "sources": [{"doc": "nfit_academic_regulations_r2024.pdf", "page": 1}],
  "dont_know": false
}
```

## Project layout

```text
helpdesk/        ingestion, chunking, retrieval, rule resolution,
                 generation, validation, and the central pipeline
ask.py           single-question terminal interface
run_questions.py batch question runner
eval/            test set, evaluator, and experiment log
data/            supplied document pack (local only)
```

## Security

- API keys are loaded from `.env` and are never written to logs or committed.
- The document pack is never committed.
- No web search is used to answer student questions.
