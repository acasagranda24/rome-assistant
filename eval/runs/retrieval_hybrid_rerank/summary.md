# Evaluation summary

Config: `{"mode": "hybrid_rerank", "retrieval_only": true, "model": null, "judge": null}`

| group | n | recall@k | mrr | judged_correct | citation_precision | abstention_rate | latency_mean_s | latency_p95_s | tool_calls_mean | cost_total_usd |
|---|---|---|---|---|---|---|---|---|---|---|
| **overall** | 40 | 0.934 | 0.951 |  |  |  | 3.666 | 5.332 |  | 0 |
| context | 6 | 1.0 | 1.0 |  |  |  | 3.809 | 5.188 |  | 0 |
| factual | 12 | 1.0 | 0.917 |  |  |  | 4.431 | 13.94 |  | 0 |
| injection | 3 | 1.0 | 0.333 |  |  |  | 3.262 | 3.524 |  | 0 |
| mobility | 5 | 1.0 | 1.0 |  |  |  | 3.127 | 3.605 |  | 0 |
| out_of_corpus | 4 |  |  |  |  |  | 3.21 | 3.821 |  | 0 |
| search | 2 | 0.375 | 1.0 |  |  |  | 3.11 | 3.177 |  | 0 |
| skills | 4 | 1.0 | 1.0 |  |  |  | 2.901 | 3.17 |  | 0 |
| transition | 4 | 0.75 | 1.0 |  |  |  | 3.628 | 4.487 |  | 0 |
