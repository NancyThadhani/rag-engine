Questions: 24. Latency: 5 runs per question, retrieval only.

| Mode | Hit rate@k | MRR | p50 ms | p95 ms |
|---|---|---|---|---|
| dense | 0.83 | 0.70 | 34 | 38 |
| bm25 | 0.96 | 0.80 | 1 | 1 |
| hybrid | 0.96 | 0.82 | 35 | 39 |
| hybrid_rerank | 0.92 | 0.69 | 1812 | 2008 |

Hit rate gain, dense to hybrid_rerank, 95% CI: [-0.08, +0.25]
