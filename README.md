# Table-aware hybrid RAG engine

Ask questions about PDFs and get answers with page-level citations. Every retrieval choice here was measured, including the ones that did not work.

![Answer with citation](docs/answer.png)

## Results

24 questions over 4 quarterly results PDFs from Infosys and TCS (104 chunks, 33 with tables), on a laptop CPU with 16 GB RAM.

**Adding the document name to each chunk** was the biggest win. Many chunks never said which company or quarter they described.

| Mode | Hit rate@5 before | Hit rate@5 after | MRR after | p95 after |
|---|---|---|---|---|
| Dense | 0.71 | 0.83 | 0.70 | 44 ms |
| BM25 | 0.83 | 0.96 | 0.80 | 1 ms |
| **Hybrid (default)** | **0.71** | **0.96** | **0.82** | **42 ms** |
| Hybrid + reranker | 0.75 | 0.92 | 0.69 | 1,934 ms |

**The cross-encoder reranker is off by default.** It was about 46 times slower at p95 and ranked the right page lower.

| Ragas (12 questions) | Dense | Hybrid |
|---|---|---|
| Context recall | 0.75 | 0.96 |
| Faithfulness | not measured | 0.83 |

Answers use gpt-oss-120b and are judged by gpt-oss-20b.

## How it works

PDF -> Docling -> structure-aware chunks with document titles -> Qdrant (dense) + BM25 -> reciprocal rank fusion -> LLM -> citation check

The model cites passage numbers, and code maps them to files and pages. Answers with missing or invalid citations are replaced by a refusal.

![Refusal](docs/refusal.png)

## Run it

    uv sync --all-extras
    copy .env.example .env      # then add your Groq API key
    # put PDFs in data/pdfs
    uv run python scripts/ingest.py
    uv run uvicorn ragengine.api.main:app
    uv run streamlit run ui/app.py      # in a second terminal

Reproduce the benchmark:

    uv run python scripts/evaluate.py --ragas 12

## Data

Save these in `data/pdfs` with the names shown:

- `Infosys_Q1_FY27.pdf`: [Infosys Q1 FY27 press release](https://www.infosys.com/investors/reports-filings/quarterly-results/2026-2027/q1/documents/ifrs-usd-press-release.pdf)
- `Infosys_Q2_FY27.pdf`: [Infosys Q2 FY27 press release](https://www.infosys.com/investors/reports-filings/quarterly-results/2026-2027/q2/documents/ifrs-usd-press-release.pdf)
- `TCS_Q1_FY27.pdf`: [TCS Q1 FY27 press release](https://www.tcs.com/content/dam/tcs/investor-relations/financial-statements/2026-27/q1/IND%20AS/Press%20Release%20-%20INR.pdf)
- `TCS_Q2_FY27.pdf`: [TCS Q2 FY27 press release](https://www.tcs.com/content/dam/tcs/investor-relations/financial-statements/2026-27/q2/IND%20AS/Press%20Release%20-%20INR.pdf)

## Limitations

- The benchmark is small. The 95% interval for hybrid over dense hit rate is +0.00 to +0.29.
- Questions and reference answers were written with AI help. Checking them by hand against the PDFs is in progress.
- Hybrid was chosen on the same questions reported here, so a separate test set is needed.
- Charts and images are not read, and scanned PDFs need OCR turned on.
- A valid citation shows where a claim came from, not that it is correct.

## Next

Larger held-out test set, figure captioning, a tested Docker setup and a live demo.