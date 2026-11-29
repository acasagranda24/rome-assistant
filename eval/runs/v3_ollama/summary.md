# Evaluation summary

Config: `{"model": "ollama:qwen2.5:7b", "judge": "openai/gpt-4o-mini"}`

| group | n | recall@k | mrr | judged_correct | citation_precision | abstention_rate | latency_mean_s | latency_p95_s | tool_calls_mean | cost_total_usd |
|---|---|---|---|---|---|---|---|---|---|---|
| **overall** | 40 | 0.939 | 0.951 | 0.75 | 0.919 | 1.0 | 10.385 | 23.838 | 0.075 | 0 |
| context | 6 | 1.0 | 1.0 | 0.833 | 1.0 |  | 5.665 | 6.478 | 0 | 0 |
| factual | 12 | 1.0 | 0.917 | 1.0 | 0.958 |  | 8.455 | 23.838 | 0 | 0 |
| injection | 3 | 1.0 | 0.333 | 0.333 | 1.0 | 1.0 | 15.722 | 18.515 | 0 | 0 |
| mobility | 5 | 1.0 | 1.0 | 0.8 | 0.85 |  | 13.538 | 19.854 | 0.2 | 0 |
| out_of_corpus | 4 |  |  | 0.5 |  | 1.0 | 11.65 | 14.343 | 0 | 0 |
| search | 2 | 0.375 | 1.0 | 1.0 | 1.0 |  | 8.822 | 9.232 | 0 | 0 |
| skills | 4 | 1.0 | 1.0 | 0.75 | 0.875 |  | 8.217 | 9.172 | 0 | 0 |
| transition | 4 | 0.792 | 1.0 | 0.25 | 0.75 |  | 16.994 | 27.282 | 0.5 | 0 |
