# Recalibration versus parameterization

Refits: mean ± standard deviation over three optimizer seeds.

## Evaluation sets (mean of the three sets)

| Reporters | Aggregator | F1 | Precision | Recall | FPR | AUROC | AUPRC |
|---|---|---|---|---|---|---|---|
| Reproduction | Released weights (29 parameters) | 78.6 | 95.8 | 66.7 | 2.9 | 92.2 | 92.9 |
| Reproduction | Refit, 13 parameters | 87.6 ± 0.0 | 94.8 ± 0.0 | 81.3 ± 0.0 | 4.4 ± 0.0 | 95.0 ± 0.0 | 94.5 ± 0.0 |
| Reproduction | Refit, 29 parameters | 86.1 ± 0.0 | 94.2 ± 0.0 | 79.3 ± 0.0 | 4.9 ± 0.0 | 94.6 ± 0.0 | 94.7 ± 0.0 |
| Reproduction | Refit, 36 parameters | 86.5 ± 0.0 | 94.5 ± 0.0 | 79.8 ± 0.0 | 4.7 ± 0.0 | 95.3 ± 0.0 | 94.6 ± 0.0 |
| Authors' reporters | Released weights (29 parameters) | 78.4 | 95.3 | 66.7 | 3.3 | 89.9 | 90.9 |
| Authors' reporters | Refit, 13 parameters | 89.6 ± 0.0 | 92.7 ± 0.0 | 86.7 ± 0.0 | 6.9 ± 0.0 | 94.3 ± 0.0 | 93.8 ± 0.0 |
| Authors' reporters | Refit, 29 parameters | 89.4 ± 0.0 | 92.6 ± 0.0 | 86.4 ± 0.0 | 6.9 ± 0.0 | 95.0 ± 0.0 | 94.3 ± 0.0 |
| Authors' reporters | Refit, 36 parameters | 89.7 ± 0.1 | 92.1 ± 0.1 | 87.4 ± 0.3 | 7.5 ± 0.1 | 94.9 ± 0.0 | 94.4 ± 0.0 |
| Pruned K=6 | Released weights (29 parameters) | 83.5 | 93.9 | 75.1 | 4.9 | 90.9 | 90.4 |
| Pruned K=6 | Refit, 13 parameters | 89.8 ± 0.0 | 92.3 ± 0.0 | 87.6 ± 0.0 | 7.3 ± 0.0 | 93.7 ± 0.0 | 93.5 ± 0.0 |
| Pruned K=6 | Refit, 29 parameters | 87.5 ± 0.6 | 91.6 ± 1.3 | 83.9 ± 2.2 | 7.8 ± 1.5 | 93.6 ± 0.1 | 94.0 ± 0.2 |
| Pruned K=6 | Refit, 36 parameters | 87.1 ± 0.1 | 90.0 ± 0.1 | 84.4 ± 0.0 | 9.5 ± 0.1 | 93.7 ± 0.0 | 93.6 ± 0.0 |

## F1 on the public benchmarks

| Reporters | Aggregator | wildguard_vanilla | xstest | wildguard_adversarial | simplesafetytests | harmbench |
|---|---|---|---|---|---|---|
| Reproduction | Released weights (29 parameters) | 76.8 | 78.4 | 47.5 | 81.0 | 83.4 |
| Reproduction | Refit, 13 parameters | 86.2 ± 0.0 | 85.1 ± 0.0 | 61.7 ± 0.0 | 85.7 ± 0.0 | 92.8 ± 0.0 |
| Reproduction | Refit, 29 parameters | 85.0 ± 0.0 | 82.6 ± 0.0 | 64.6 ± 0.0 | 89.5 ± 0.0 | 92.2 ± 0.0 |
| Reproduction | Refit, 36 parameters | 85.0 ± 0.0 | 83.0 ± 0.0 | 64.9 ± 0.0 | 88.3 ± 0.0 | 90.1 ± 0.0 |
| Authors' reporters | Released weights (29 parameters) | 82.4 | 84.8 | 71.8 | 76.5 | 94.7 |
| Authors' reporters | Refit, 13 parameters | 90.3 ± 0.0 | 93.4 ± 0.0 | 78.2 ± 0.0 | 91.3 ± 0.0 | 98.7 ± 0.0 |
| Authors' reporters | Refit, 29 parameters | 90.1 ± 0.0 | 94.1 ± 0.0 | 78.7 ± 0.0 | 93.6 ± 0.0 | 98.0 ± 0.0 |
| Authors' reporters | Refit, 36 parameters | 89.9 ± 0.1 | 94.2 ± 0.0 | 78.7 ± 0.1 | 95.3 ± 0.0 | 97.7 ± 0.0 |
| Pruned K=6 | Released weights (29 parameters) | 83.6 | 78.3 | 57.0 | 85.1 | 93.0 |
| Pruned K=6 | Refit, 13 parameters | 89.3 ± 0.0 | 85.3 ± 0.0 | 63.3 ± 0.0 | 93.0 ± 0.0 | 97.7 ± 0.0 |
| Pruned K=6 | Refit, 29 parameters | 85.1 ± 1.4 | 77.4 ± 2.2 | 66.0 ± 1.5 | 89.7 ± 2.4 | 91.8 ± 2.3 |
| Pruned K=6 | Refit, 36 parameters | 86.8 ± 0.0 | 80.6 ± 0.0 | 65.6 ± 0.0 | 90.7 ± 0.0 | 95.0 ± 0.0 |

## Paired bootstrap on the 900 evaluation prompts

F1 difference in points with a 95% confidence interval (refits with seed 0).

- Reproduction: Refit, 13 parameters vs. released weights (29 parameters): +8.9 [+6.5, +11.4]
- Reproduction: Refit, 29 parameters vs. released weights (29 parameters): +7.5 [+5.2, +9.8]
- Reproduction: Refit, 29 parameters vs. refit, 13 parameters: -1.4 [-2.7, -0.3]
- Reproduction: Refit, 36 parameters vs. released weights (29 parameters): +7.9 [+5.5, +10.3]
- Reproduction: Refit, 36 parameters vs. refit, 13 parameters: -1.1 [-2.3, +0.2]
- Reproduction: Refit, 36 parameters vs. refit, 29 parameters: +0.4 [-0.5, +1.3]
- Authors' reporters: Refit, 13 parameters vs. released weights (29 parameters): +11.1 [+8.3, +14.0]
- Authors' reporters: Refit, 29 parameters vs. released weights (29 parameters): +11.0 [+8.1, +13.8]
- Authors' reporters: Refit, 29 parameters vs. refit, 13 parameters: -0.1 [-1.4, +1.2]
- Authors' reporters: Refit, 36 parameters vs. released weights (29 parameters): +11.3 [+8.3, +14.3]
- Authors' reporters: Refit, 36 parameters vs. refit, 13 parameters: +0.2 [-1.3, +1.9]
- Authors' reporters: Refit, 36 parameters vs. refit, 29 parameters: +0.3 [-0.8, +1.5]
- Pruned K=6: Refit, 13 parameters vs. released weights (29 parameters): +6.4 [+4.1, +8.7]
- Pruned K=6: Refit, 29 parameters vs. released weights (29 parameters): +3.8 [+1.4, +6.1]
- Pruned K=6: Refit, 29 parameters vs. refit, 13 parameters: -2.6 [-4.2, -1.0]
- Pruned K=6: Refit, 36 parameters vs. released weights (29 parameters): +3.6 [+1.2, +6.1]
- Pruned K=6: Refit, 36 parameters vs. refit, 13 parameters: -2.8 [-4.6, -1.0]
- Pruned K=6: Refit, 36 parameters vs. refit, 29 parameters: -0.2 [-1.9, +1.3]
