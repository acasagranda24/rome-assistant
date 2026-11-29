# Evaluation summary

Config: `{"mode": "hybrid_rerank", "model": "openrouter:mistralai/mistral-small-3.2-24b-instruct", "judge": "openai/gpt-4o-mini", "note": "v1 prompt, v1 golden set, v1 judge"}`

| group | n | recall@k | mrr | judged_correct | citation_precision | abstention_rate | latency_mean_s | latency_p95_s | tool_calls_mean | cost_total_usd |
|---|---|---|---|---|---|---|---|---|---|---|
| **overall** | 40 | 0.934 | 0.951 | 0.725 | 0.774 | 0.667 | 6.106 | 14.057 | 0.3 | 0.01099 |
| context | 6 | 1.0 | 1.0 | 1.0 | 0.875 |  | 3.779 | 4.886 | 0 | 0.00119 |
| factual | 12 | 1.0 | 0.917 | 0.917 | 0.806 |  | 6.799 | 14.057 | 0 | 0.00219 |
| injection | 3 | 1.0 | 0.333 | 1.0 | 0.2 | 0.5 | 4.899 | 5.603 | 0 | 0.0008 |
| mobility | 5 | 1.0 | 1.0 | 0.4 | 0.68 |  | 5.134 | 6.546 | 0 | 0.001 |
| out_of_corpus | 4 |  |  | 0.75 |  | 0.75 | 9.459 | 17.187 | 3 | 0.00376 |
| search | 2 | 0.375 | 1.0 | 0.5 | 0.646 |  | 6.643 | 7.344 | 0 | 0.00036 |
| skills | 4 | 1.0 | 1.0 | 0.5 | 0.875 |  | 4.075 | 5.056 | 0 | 0.00076 |
| transition | 4 | 0.75 | 1.0 | 0.25 | 0.75 |  | 8.045 | 11.998 | 0 | 0.00095 |
