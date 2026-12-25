Questions: 24. Latency: 5 runs per question, retrieval only.

| Mode | Hit rate@k | MRR | p50 ms | p95 ms |
|---|---|---|---|---|
| dense | 0.88 | 0.72 | 40 | 47 |
| bm25 | 0.92 | 0.80 | 1 | 1 |
| hybrid | 0.96 | 0.83 | 40 | 45 |
| hybrid_rerank | 0.88 | 0.68 | 1952 | 2132 |

Hit rate gain, dense to hybrid, 95% CI: [+0.00, +0.21]
