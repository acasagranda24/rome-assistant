# Evaluation summary

Config: `{"mode": "bm25", "retrieval_only": true, "model": null, "judge": null}`

| group | n | recall@k | mrr | judged_correct | citation_precision | abstention_rate | latency_mean_s | latency_p95_s | tool_calls_mean | cost_total_usd |
|---|---|---|---|---|---|---|---|---|---|---|
| **overall** | 40 | 0.915 | 0.696 |  |  |  | 0.005 | 0.008 |  | 0 |
| context | 6 | 1.0 | 0.867 |  |  |  | 0.004 | 0.004 |  | 0 |
| factual | 12 | 1.0 | 0.732 |  |  |  | 0.004 | 0.006 |  | 0 |
| injection | 3 | 1.0 | 0.5 |  |  |  | 0.008 | 0.012 |  | 0 |
| mobility | 5 | 0.9 | 0.5 |  |  |  | 0.005 | 0.007 |  | 0 |
| out_of_corpus | 4 |  |  |  |  |  | 0.004 | 0.005 |  | 0 |
| search | 2 | 0.062 | 0.167 |  |  |  | 0.004 | 0.005 |  | 0 |
| skills | 4 | 1.0 | 0.75 |  |  |  | 0.003 | 0.004 |  | 0 |
| transition | 4 | 0.875 | 0.833 |  |  |  | 0.007 | 0.008 |  | 0 |
