Questions: 24. Latency: 5 runs per question, retrieval only.

| Mode | Hit rate@k | MRR | p50 ms | p95 ms |
|---|---|---|---|---|
| dense | 0.71 | 0.50 | 39 | 44 |
| bm25 | 0.83 | 0.70 | 1 | 1 |
| hybrid | 0.71 | 0.63 | 39 | 44 |
| hybrid_rerank | 0.75 | 0.54 | 1910 | 2143 |

Hit rate gain, dense to hybrid, 95% CI: [-0.12, +0.12]
