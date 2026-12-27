# Table-aware hybrid RAG engine

![CI](https://github.com/NancyThadhani/rag-engine/actions/workflows/ci.yml/badge.svg)

Ask questions about PDFs and get answers with page-level citations. Every retrieval choice here was measured, including the ones that did not work.

**Hybrid search hit rate@5 went from 71% to 96%** on a 24-question benchmark, at 45 ms p95 retrieval latency on a laptop CPU.

![Answer with citation](docs/answer.png)

## Results

24 questions over 4 quarterly results PDFs from Infosys and TCS (104 chunks, 33 with tables), on a laptop CPU with 16 GB RAM.

**Adding the document name to each chunk was the biggest win.** Many chunks never said which company or quarter they described. For hybrid search this fixed 6 questions and broke none (95% CI for the gain: +0.08 to +0.42).

| Mode | Hit rate@5 before | Hit rate@5 after | MRR before | MRR after | p95 after |
|---|---|---|---|---|---|
| Dense | 0.71 | 0.88 | 0.50 | 0.72 | 47 ms |
| BM25 | 0.83 | 0.92 | 0.70 | 0.80 | 1 ms |
| **Hybrid (default)** | **0.71** | **0.96** | **0.63** | **0.83** | **45 ms** |
| Hybrid + reranker | 0.75 | 0.88 | 0.54 | 0.68 | 2,132 ms |

**The cross-encoder reranker is off by default.** It was about 47 times slower at p95 and ranked the right page lower.

## How it works

```mermaid
flowchart LR
  subgraph Ingestion
    A[PDFs] --> B[Docling] --> C[Chunks + document titles]
    C --> D[(Qdrant dense)]
    C --> E[(BM25)]
  end
  subgraph Query
    Q[Question] --> D & E
    D & E --> F[Reciprocal rank fusion] --> G[LLM] --> H[Citation check]
    H -->|valid| I[Answer + page]
    H -->|missing or invalid| J[Refusal]
  end
```

The model cites passage numbers, and code maps them to files and pages. Answers with missing or invalid citations are replaced by a refusal.

![Refusal](docs/refusal.png)

## Data

Save these in `data/pdfs` with the names shown:

- `Infosys_Q1_FY27.pdf`: [Infosys Q1 FY27 press release](https://www.infosys.com/investors/reports-filings/quarterly-results/2026-2027/q1/documents/ifrs-usd-press-release.pdf)
- `Infosys_Q2_FY27.pdf`: [Infosys Q2 FY27 press release](https://www.infosys.com/investors/reports-filings/quarterly-results/2026-2027/q2/documents/ifrs-usd-press-release.pdf)
- `TCS_Q1_FY27.pdf`: [TCS Q1 FY27 press release](https://www.tcs.com/content/dam/tcs/investor-relations/financial-statements/2026-27/q1/IND%20AS/Press%20Release%20-%20INR.pdf)
- `TCS_Q2_FY27.pdf`: [TCS Q2 FY27 press release](https://www.tcs.com/content/dam/tcs/investor-relations/financial-statements/2026-27/q2/IND%20AS/Press%20Release%20-%20INR.pdf)

## Run it

    uv sync --all-extras
    copy .env.example .env      # then add your Groq API key
    uv run python scripts/ingest.py
    uv run uvicorn ragengine.api.main:app
    uv run streamlit run ui/app.py      # in a second terminal

Run the benchmark with the app closed:

    uv run python scripts/evaluate.py

For the "before" scores, set `RAG_ADD_DOCUMENT_TITLE=false` and `RAG_QDRANT_PATH=data/qdrant_no_title`, then ingest and evaluate again.

## Tests

    uv run pytest
    uvx ruff check .

## How the benchmark was checked

Questions were drafted with AI help, then checked against the source PDF text (`scripts/show_evidence.py`). That caught one wrong reference answer, where a growth rate had been read as a change in revenue share, and three questions that were ambiguous or unclear.

## Limitations

- The benchmark is small. Hybrid's lead over dense is not conclusive (95% CI: +0.00 to +0.21).
- Hybrid was chosen on the same questions reported here, so a separate test set is needed.
- Charts and images are not read, and scanned PDFs need OCR turned on.
- A valid citation shows where a claim came from, not that it is correct.

## Next

Ragas scores for context recall and faithfulness, a larger held-out test set, figure captioning, a script to download the PDFs, a tested Docker setup and a live demo.
