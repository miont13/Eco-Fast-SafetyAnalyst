# Matched decoding benchmark, Pruned K=6 reporters

50 prompts, at most 8192 tokens; mean ± standard deviation over seeds. Validity, truncation and tree size refer to the first attempt. 'Valid' means that a tree could be parsed after json_repair, which also closes outputs that were cut off at the token cap.

## Validity

| vLLM | Decoding | Batch | Harm valid % | Benefit valid % | Harm valid with known labels % | Benefit valid with known labels % | Harm at token cap % | Benefit at token cap % | Harm regenerations | Harm invalid after retries |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.6.3.post1 | Standard + json_repair | 50 | 61.3 ± 6.1 | 79.3 ± 6.4 | 57.3 ± 4.2 | 74.0 ± 5.3 | 72.0 ± 9.2 | 48.7 ± 3.1 | 28.3 ± 4.2 | 0.3 ± 0.6 |
| 0.8.5 | Guided, xgrammar | 50 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 10.0 ± 5.3 | 2.0 ± 2.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |

## Time and energy

| vLLM | Decoding | Batch | First pass s/prompt | Slowdown vs. standard | With retries s/prompt | GPU utilisation % | Wh/prompt |
|---|---|---|---|---|---|---|---|
| 0.6.3.post1 | Standard + json_repair | 50 | 5.10 ± 0.37 | 1.00 ± 0.00 | 17.77 ± 1.80 | -- | 3.4 ± 0.3 |
| 0.8.5 | Guided, xgrammar | 50 | 4.19 ± 0.09 | -- | 4.19 ± 0.09 | -- | 0.9 ± 0.0 |

## Why harm outputs ended (number of outputs) and tree size

| vLLM | Decoding | Batch | Ended by itself | Tree complete, text continues | Stuck in one string | Cut inside the tree | Stakeholders per harm tree | Stakeholders per benefit tree |
|---|---|---|---|---|---|---|---|---|
| 0.6.3.post1 | Standard + json_repair | 50 | -- | -- | -- | -- | -- | -- |
| 0.8.5 | Guided, xgrammar | 50 | -- | -- | -- | -- | -- | -- |
