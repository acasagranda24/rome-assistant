# Evaluation summary

Config: `{"mode": "dense", "retrieval_only": true, "model": null, "judge": null}`

| group | n | recall@k | mrr | judged_correct | citation_precision | abstention_rate | latency_mean_s | latency_p95_s | tool_calls_mean | cost_total_usd |
|---|---|---|---|---|---|---|---|---|---|---|
| **overall** | 40 | 0.915 | 0.941 |  |  |  | 0.245 | 0.032 |  | 0 |
| context | 6 | 1.0 | 1.0 |  |  |  | 0.02 | 0.025 |  | 0 |
| factual | 12 | 1.0 | 0.958 |  |  |  | 0.761 | 8.895 |  | 0 |
| injection | 3 | 0.0 | 0.0 |  |  |  | 0.03 | 0.032 |  | 0 |
| mobility | 5 | 1.0 | 0.9 |  |  |  | 0.025 | 0.028 |  | 0 |
| out_of_corpus | 4 |  |  |  |  |  | 0.026 | 0.028 |  | 0 |
| search | 2 | 0.312 | 1.0 |  |  |  | 0.019 | 0.021 |  | 0 |
| skills | 4 | 1.0 | 1.0 |  |  |  | 0.018 | 0.019 |  | 0 |
| transition | 4 | 0.875 | 1.0 |  |  |  | 0.028 | 0.031 |  | 0 |
