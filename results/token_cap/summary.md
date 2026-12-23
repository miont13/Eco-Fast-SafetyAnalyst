# Released weights and refits on trees with 4,096 and 8,192 tokens

Our reproduction reporters' trees for the same prompts. Evaluation sets 1-3, mean of the three sets.

| Tokens | Weights | F1 | Precision | Recall | FPR | AUROC | AUPRC |
|---|---|---|---|---|---|---|---|
| 4,096 | Released weights | 78.6 | 95.8 | 66.7 | 2.9 | 92.2 | 92.9 |
| 4,096 | Refit, 13 parameters | 87.6 | 94.8 | 81.3 | 4.4 | 95.0 | 94.5 |
| 4,096 | Refit on 8,192-token trees, 13 parameters | 88.7 | 93.6 | 84.2 | 5.8 | 94.4 | 93.7 |
| 4,096 | Refit, 29 parameters | 86.1 | 94.2 | 79.3 | 4.9 | 94.6 | 94.7 |
| 4,096 | Refit on 8,192-token trees, 29 parameters | 88.7 | 92.8 | 85.1 | 6.7 | 94.0 | 92.2 |
| 8,192 | Released weights | 79.8 | 94.8 | 68.9 | 3.8 | 90.5 | 91.4 |
| 8,192 | Refit, 13 parameters | 86.8 | 94.6 | 80.2 | 4.7 | 93.9 | 94.0 |
| 8,192 | Refit on 8,192-token trees, 13 parameters | 88.5 | 93.4 | 84.2 | 6.0 | 94.6 | 93.8 |
| 8,192 | Refit, 29 parameters | 85.9 | 94.7 | 78.7 | 4.4 | 93.8 | 94.2 |
| 8,192 | Refit on 8,192-token trees, 29 parameters | 87.7 | 92.6 | 83.3 | 6.7 | 93.5 | 92.3 |

Leaves per tree on the evaluation sets: 175 at 4,096 tokens, 330 at 8,192 tokens.

## Paired bootstrap on the 900 evaluation prompts

Difference in points with a 95% confidence interval.

- released: 8192 - 4096: F1 +1.2 [-2.4, +4.5], AUROC -1.6 [-3.4, -0.1]
- refit13: 8192 - 4096: F1 -0.8 [-3.3, +1.8], AUROC -1.1 [-2.6, +0.3]
- refit13_8192: 8192 - 4096: F1 -0.1 [-2.3, +2.0], AUROC +0.2 [-1.1, +1.4]
- refit29: 8192 - 4096: F1 -0.2 [-2.8, +2.6], AUROC -0.8 [-2.2, +0.5]
- refit29_8192: 8192 - 4096: F1 -1.0 [-3.6, +1.2], AUROC -0.5 [-1.9, +0.8]
- 8192: refit13 - released: F1 +7.0 [+4.8, +9.2], AUROC +3.4 [+2.1, +4.7]
- 8192: refit13_8192 - released: F1 +8.8 [+6.2, +11.1], AUROC +4.1 [+2.8, +5.4]
- 8192: refit29 - released: F1 +6.1 [+4.1, +8.4], AUROC +3.3 [+2.0, +4.6]
- 8192: refit29_8192 - released: F1 +7.9 [+5.3, +10.5], AUROC +3.0 [+1.6, +4.3]

## The 8,192-token trees

Kept outputs (after regeneration) that reached the cap, over the calibration set and all test sets: harm 67%, benefit 85%. Invalid after five regenerations: 0 harm, 3 benefit of 3,725 trees.
