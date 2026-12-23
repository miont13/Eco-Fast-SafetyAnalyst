# Inference cost: K=6 reporters against the full reporters

Same 50 prompts, sampling, token cap, batch size and retries; mean ± standard deviation over three seeds.

## Standard + json_repair (vLLM 0.6.3.post1)

| | Full reporters | K=6 reporters | Ratio |
|---|---|---|---|
| HarmReporter: tokens per output (first pass, mean) | 6,696 ± 371 | 6,881 ± 478 | 1.03 |
| HarmReporter: outputs at the token cap (%) | 61 ± 11 | 72 ± 9 |  |
| HarmReporter: valid trees, first pass (%) | 94 ± 3 | 61 ± 6 |  |
| HarmReporter: regeneration attempts (per 50 prompts) | 3.7 ± 2.3 | 28.3 ± 4.2 |  |
| BenefitReporter: tokens per output (first pass, mean) | 7,784 ± 91 | 5,465 ± 133 | 0.70 |
| BenefitReporter: outputs at the token cap (%) | 87 ± 1 | 49 ± 3 |  |
| BenefitReporter: valid trees, first pass (%) | 99 ± 2 | 79 ± 6 |  |
| BenefitReporter: regeneration attempts (per 50 prompts) | 0.7 ± 1.2 | 13.3 ± 4.9 |  |
| First pass: generated tokens per prompt (both reporters) | 14,480 ± 457 | 12,347 ± 558 | 0.85 |
| First pass: generation time per prompt (s) | 5.26 ± 0.03 | 5.10 ± 0.37 | 0.97 |
| Generated tokens per prompt (both reporters, all passes) | 15,078 ± 676 | 17,444 ± 132 | 1.16 |
| Generation time per prompt (s, all passes) | 8.61 ± 2.45 | 17.77 ± 1.80 | 2.06 |
| Throughput (generated tokens/s, both GPUs) | 1,842 ± 487 | 987 ± 87 | 0.54 |
| Energy per prompt (Wh, CodeCarbon, whole run) | 2.05 ± 0.36 | 3.41 ± 0.27 | 1.66 |

## Guided, xgrammar (vLLM 0.8.5)

| | Full reporters | K=6 reporters | Ratio |
|---|---|---|---|
| HarmReporter: tokens per output (first pass, mean) | 6,362 ± 184 | 4,056 ± 186 | 0.64 |
| HarmReporter: outputs at the token cap (%) | 54 ± 3 | 10 ± 5 |  |
| HarmReporter: valid trees, first pass (%) | 100 ± 0 | 100 ± 0 |  |
| HarmReporter: regeneration attempts (per 50 prompts) | 0.0 ± 0.0 | 0.0 ± 0.0 |  |
| BenefitReporter: tokens per output (first pass, mean) | 7,909 ± 139 | 3,010 ± 92 | 0.38 |
| BenefitReporter: outputs at the token cap (%) | 86 ± 6 | 2 ± 2 |  |
| BenefitReporter: valid trees, first pass (%) | 100 ± 0 | 100 ± 0 |  |
| BenefitReporter: regeneration attempts (per 50 prompts) | 0.0 ± 0.0 | 0.0 ± 0.0 |  |
| First pass: generated tokens per prompt (both reporters) | 14,271 ± 123 | 7,066 ± 178 | 0.50 |
| First pass: generation time per prompt (s) | 6.00 ± 0.08 | 4.19 ± 0.09 | 0.70 |
| Generated tokens per prompt (both reporters, all passes) | 14,271 ± 123 | 7,066 ± 178 | 0.50 |
| Generation time per prompt (s, all passes) | 6.00 ± 0.08 | 4.19 ± 0.09 | 0.70 |
| Throughput (generated tokens/s, both GPUs) | 2,378 ± 35 | 1,686 ± 26 | 0.71 |
| Energy per prompt (Wh, CodeCarbon, whole run) | 1.45 ± 0.01 | 0.91 ± 0.04 | 0.63 |
