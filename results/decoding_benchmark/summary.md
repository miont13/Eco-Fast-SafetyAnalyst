# Matched decoding benchmark

50 prompts, at most 8192 tokens; mean ± standard deviation over seeds. Validity, truncation and tree size refer to the first attempt. 'Valid' means that a tree could be parsed after json_repair, which also closes outputs that were cut off at the token cap.

## Validity

| vLLM | Decoding | Batch | Harm valid % | Benefit valid % | Harm valid with known labels % | Benefit valid with known labels % | Harm at token cap % | Benefit at token cap % | Harm regenerations | Harm invalid after retries |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.6.3.post1 | Guided, lm-format-enforcer | 25 | 86.0 ± 5.3 | 100.0 ± 0.0 | 86.0 ± 5.3 | 100.0 ± 0.0 | 78.7 ± 7.0 | 92.0 ± 2.0 | 10.3 ± 6.5 | 0.0 ± 0.0 |
| 0.6.3.post1 | Guided, outlines | 50 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 52.7 ± 4.2 | 80.0 ± 3.5 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| 0.6.3.post1 | Standard + json_repair | 25 | 92.7 ± 3.1 | 100.0 ± 0.0 | 86.7 ± 4.2 | 76.0 ± 4.0 | 62.7 ± 9.5 | 86.0 ± 7.2 | 4.3 ± 2.1 | 0.0 ± 0.0 |
| 0.6.3.post1 | Standard + json_repair | 50 | 94.0 ± 3.5 | 98.7 ± 2.3 | 84.0 ± 3.5 | 78.7 ± 2.3 | 61.3 ± 11.0 | 86.7 ± 1.2 | 3.7 ± 2.3 | 0.0 ± 0.0 |
| 0.8.5 | Standard + json_repair | 50 | 96.0 ± 2.0 | 98.0 ± 0.0 | 87.3 ± 3.1 | 76.0 ± 5.3 | 64.0 ± 6.0 | 85.3 ± 1.2 | 2.0 ± 1.0 | 0.0 ± 0.0 |
| 0.8.5 | Guided, xgrammar | 50 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 54.0 ± 3.5 | 86.0 ± 6.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |

## Time and energy

| vLLM | Decoding | Batch | First pass s/prompt | Slowdown vs. standard | With retries s/prompt | GPU utilisation % | Wh/prompt |
|---|---|---|---|---|---|---|---|
| 0.6.3.post1 | Guided, lm-format-enforcer | 25 | 368.63 ± 21.40 | 51.09 ± 2.24 | 447.90 ± 61.36 | 1.6 ± 0.1 | 43.2 ± 6.2 |
| 0.6.3.post1 | Guided, outlines | 50 | 50.88 ± 1.48 | 9.67 ± 0.23 | 50.88 ± 1.48 | 7.7 ± 0.5 | 5.7 ± 0.3 |
| 0.6.3.post1 | Standard + json_repair | 25 | 7.21 ± 0.14 | 1.00 ± 0.00 | 10.79 ± 2.42 | 75.2 ± 1.4 | 2.3 ± 0.3 |
| 0.6.3.post1 | Standard + json_repair | 50 | 5.26 ± 0.03 | 1.00 ± 0.00 | 8.61 ± 2.45 | 75.2 ± 1.0 | 2.1 ± 0.4 |
| 0.8.5 | Standard + json_repair | 50 | 5.27 ± 0.03 | 1.00 ± 0.00 | 8.55 ± 1.18 | 73.0 ± 1.2 | 2.0 ± 0.2 |
| 0.8.5 | Guided, xgrammar | 50 | 6.00 ± 0.08 | 1.14 ± 0.01 | 6.00 ± 0.08 | 63.8 ± 0.7 | 1.5 ± 0.0 |

## Why harm outputs ended (number of outputs) and tree size

| vLLM | Decoding | Batch | Ended by itself | Tree complete, text continues | Stuck in one string | Cut inside the tree | Stakeholders per harm tree | Stakeholders per benefit tree |
|---|---|---|---|---|---|---|---|---|
| 0.6.3.post1 | Guided, lm-format-enforcer | 25 | 10.7 ± 3.5 | 0.0 ± 0.0 | 21.3 ± 2.1 | 18.0 ± 4.4 | 6.8 ± 0.1 | 9.4 ± 0.1 |
| 0.6.3.post1 | Guided, outlines | 50 | 23.7 ± 2.1 | 0.0 ± 0.0 | 0.0 ± 0.0 | 26.3 ± 2.1 | 12.3 ± 0.9 | 9.6 ± 0.2 |
| 0.6.3.post1 | Standard + json_repair | 25 | 18.7 ± 4.7 | 5.7 ± 1.2 | 0.0 ± 0.0 | 25.7 ± 4.5 | 11.1 ± 0.1 | 9.5 ± 0.3 |
| 0.6.3.post1 | Standard + json_repair | 50 | 19.3 ± 5.5 | 3.0 ± 1.7 | 0.0 ± 0.0 | 27.7 ± 3.8 | 10.7 ± 0.8 | 9.5 ± 0.4 |
| 0.8.5 | Standard + json_repair | 50 | 18.0 ± 3.0 | 3.0 ± 1.7 | 0.0 ± 0.0 | 29.0 ± 1.7 | 10.9 ± 0.9 | 9.4 ± 0.2 |
| 0.8.5 | Guided, xgrammar | 50 | 23.0 ± 1.7 | 0.0 ± 0.0 | 0.3 ± 0.6 | 26.7 ± 2.1 | 12.0 ± 0.6 | 9.8 ± 0.1 |
