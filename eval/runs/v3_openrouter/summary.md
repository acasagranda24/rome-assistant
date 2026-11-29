# Evaluation summary

Config: `{"mode": "hybrid_rerank", "model": "openrouter:mistralai/mistral-small-3.2-24b-instruct", "judge": "openai/gpt-4o-mini", "note": "v3 prompt"}`

| group | n | recall@k | mrr | judged_correct | citation_precision | abstention_rate | latency_mean_s | latency_p95_s | tool_calls_mean | cost_total_usd |
|---|---|---|---|---|---|---|---|---|---|---|
| **overall** | 40 | 0.939 | 0.951 | 0.85 | 0.975 | 0.667 | 4.594 | 9.758 | 0.25 | 0.01065 |
| context | 6 | 1.0 | 1.0 | 1.0 | 1.0 |  | 3.268 | 5.196 | 0 | 0.00116 |
| factual | 12 | 1.0 | 0.917 | 1.0 | 1.0 |  | 3.852 | 12.057 | 0 | 0.00227 |
| injection | 3 | 1.0 | 0.333 | 0.333 | 1.0 | 0.5 | 5.01 | 9.758 | 0 | 0.00091 |
| mobility | 5 | 1.0 | 1.0 | 0.8 | 1.0 |  | 6.921 | 8.616 | 0.8 | 0.00179 |
| out_of_corpus | 4 |  |  | 1.0 |  | 0.75 | 2.609 | 3.454 | 0.5 | 0.00135 |
| search | 2 | 0.375 | 1.0 | 1.0 | 0.833 |  | 5.447 | 6.311 | 0 | 0.0005 |
| skills | 4 | 1.0 | 1.0 | 0.5 | 1.0 |  | 4.767 | 5.683 | 0 | 0.00084 |
| transition | 4 | 0.792 | 1.0 | 0.75 | 0.875 |  | 6.97 | 8.038 | 1 | 0.00184 |
