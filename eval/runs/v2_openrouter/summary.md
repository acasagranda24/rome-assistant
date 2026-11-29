# Evaluation summary

Config: `{"mode": "hybrid_rerank", "retrieval_only": false, "model": "openrouter:mistralai/mistral-small-3.2-24b-instruct", "judge": "openai/gpt-4o-mini"}`

| group | n | recall@k | mrr | judged_correct | citation_precision | abstention_rate | latency_mean_s | latency_p95_s | tool_calls_mean | cost_total_usd |
|---|---|---|---|---|---|---|---|---|---|---|
| **overall** | 40 | 0.939 | 0.951 | 0.825 | 0.946 | 0.667 | 4.989 | 13.138 | 0.35 | 0.01182 |
| context | 6 | 1.0 | 1.0 | 1.0 | 1.0 |  | 2.827 | 4.414 | 0 | 0.00111 |
| factual | 12 | 1.0 | 0.917 | 1.0 | 1.0 |  | 7.468 | 20.999 | 0 | 0.00224 |
| injection | 3 | 1.0 | 0.333 | 1.0 | 0.0 | 1.0 | 2.192 | 2.726 | 0 | 0.00065 |
| mobility | 5 | 1.0 | 1.0 | 0.6 | 1.0 |  | 5.096 | 7.472 | 0.6 | 0.00177 |
| out_of_corpus | 4 |  |  | 0.75 |  | 0.5 | 4.943 | 8.53 | 1.75 | 0.00301 |
| search | 2 | 0.375 | 1.0 | 0.5 | 0.833 |  | 5.67 | 6.894 | 0 | 0.00041 |
| skills | 4 | 1.0 | 1.0 | 0.5 | 1.0 |  | 2.945 | 4.127 | 0 | 0.00072 |
| transition | 4 | 0.792 | 1.0 | 0.75 | 0.875 |  | 4.503 | 5.499 | 1 | 0.00191 |
