Questions: 24. Latency: 5 runs per question, retrieval only.

| Mode | Hit rate@k | MRR | p50 ms | p95 ms |
|---|---|---|---|---|
| dense | 0.71 | 0.46 | 35 | 40 |
| bm25 | 0.83 | 0.67 | 1 | 1 |
| hybrid | 0.71 | 0.59 | 36 | 41 |
| hybrid_rerank | 0.75 | 0.56 | 1767 | 2031 |

Hit rate gain, dense to hybrid_rerank, 95% CI: [-0.12, +0.25]
