# Evaluation summary

Config: `{"mode": "hybrid", "retrieval_only": true, "model": null, "judge": null}`

| group | n | recall@k | mrr | judged_correct | citation_precision | abstention_rate | latency_mean_s | latency_p95_s | tool_calls_mean | cost_total_usd |
|---|---|---|---|---|---|---|---|---|---|---|
| **overall** | 40 | 0.923 | 0.868 |  |  |  | 0.251 | 0.049 |  | 0 |
| context | 6 | 1.0 | 1.0 |  |  |  | 0.038 | 0.047 |  | 0 |
| factual | 12 | 1.0 | 0.833 |  |  |  | 0.752 | 8.672 |  | 0 |
| injection | 3 | 1.0 | 0.333 |  |  |  | 0.041 | 0.049 |  | 0 |
| mobility | 5 | 1.0 | 0.867 |  |  |  | 0.035 | 0.04 |  | 0 |
| out_of_corpus | 4 |  |  |  |  |  | 0.034 | 0.035 |  | 0 |
| search | 2 | 0.188 | 0.417 |  |  |  | 0.035 | 0.039 |  | 0 |
| skills | 4 | 1.0 | 1.0 |  |  |  | 0.034 | 0.035 |  | 0 |
| transition | 4 | 0.75 | 1.0 |  |  |  | 0.04 | 0.043 |  | 0 |
