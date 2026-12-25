Questions: 24. Latency: 5 runs per question, retrieval only.

| Mode | Hit rate@k | MRR | p50 ms | p95 ms |
|---|---|---|---|---|
| dense | 0.83 | 0.70 | 39 | 44 |
| bm25 | 0.96 | 0.80 | 1 | 1 |
| hybrid | 0.96 | 0.82 | 37 | 42 |
| hybrid_rerank | 0.92 | 0.69 | 1794 | 1934 |

Hit rate gain, dense to hybrid, 95% CI: [+0.00, +0.29]

| Ragas metric | Mean | n |
|---|---|---|
| recall_dense | 0.75 | 12 |
| recall_hybrid | 0.96 | 12 |
| faithfulness | 0.83 | 12 |

Failed calls: 0. Refused answers: 0.
