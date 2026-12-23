# Matched pruning ablation

Trees of our reproduction reporters, pruned to k stakeholders per reporter list; aggregator refitted on equally pruned calibration trees. Evaluation sets 1-3, mean of the three sets; random: mean ± standard deviation over 10 draws. Every fit is the best of 3 optimizer seeds. Kept H / B: stakeholders kept per harm / benefit list. Size: length of the serialized trees relative to the unpruned trees.

## 4,096-token trees, 13 parameters

| k | Selection | F1 | AUROC | AUPRC | Kept H / B | Size % |
|---|---|---|---|---|---|---|
| all | No pruning | 87.6 | 95.0 | 94.5 | 7.5 / 5.4 | 100 |
| 2 | Heuristic (signed score) | 85.9 | 93.1 | 92.6 | 2.0 / 2.0 | 39 |
| 2 | Heuristic (absolute score) | 86.7 | 94.1 | 93.5 | 2.0 / 2.0 | 48 |
| 2 | First k | 86.1 | 93.4 | 92.7 | 2.0 / 2.0 | 40 |
| 2 | Random (10 draws) | 85.3 ± 0.7 | 93.0 ± 0.3 | 92.4 ± 0.3 | 2.0 / 2.0 | 38 |
| 4 | Heuristic (signed score) | 86.7 | 94.0 | 93.4 | 3.8 / 3.9 | 73 |
| 4 | Heuristic (absolute score) | 86.7 | 94.7 | 93.9 | 3.8 / 3.9 | 79 |
| 4 | First k | 86.6 | 94.4 | 93.6 | 3.8 / 3.9 | 74 |
| 4 | Random (10 draws) | 86.3 ± 0.6 | 94.0 ± 0.2 | 93.3 ± 0.1 | 3.8 / 3.9 | 71 |
| 6 | Heuristic (signed score) | 86.7 | 94.7 | 94.2 | 5.2 / 5.1 | 92 |
| 6 | Heuristic (absolute score) | 86.9 | 94.8 | 94.3 | 5.2 / 5.1 | 93 |
| 6 | First k | 86.8 | 94.6 | 94.1 | 5.2 / 5.1 | 91 |
| 6 | Random (10 draws) | 86.2 ± 0.3 | 94.4 ± 0.1 | 93.9 ± 0.1 | 5.2 / 5.1 | 90 |
| 6 | K=6 reporters (unpruned) | 89.8 | 93.7 | 93.5 | 4.7 / 4.7 | 80 |
| 10 | Heuristic (signed score) | 87.4 | 95.0 | 94.5 | 6.8 / 5.3 | 99 |
| 10 | Heuristic (absolute score) | 87.4 | 95.0 | 94.5 | 6.8 / 5.3 | 99 |
| 10 | First k | 87.3 | 94.9 | 94.4 | 6.8 / 5.3 | 98 |
| 10 | Random (10 draws) | 87.4 ± 0.1 | 94.9 ± 0.0 | 94.4 ± 0.0 | 6.8 / 5.3 | 98 |

## 4,096-token trees, 29 parameters

| k | Selection | F1 | AUROC | AUPRC | Kept H / B | Size % |
|---|---|---|---|---|---|---|
| all | No pruning | 86.1 | 94.6 | 94.7 | 7.5 / 5.4 | 100 |
| 2 | Heuristic (signed score) | 86.3 | 93.0 | 93.6 | 2.0 / 2.0 | 39 |
| 2 | Heuristic (absolute score) | 85.7 | 93.8 | 93.6 | 2.0 / 2.0 | 48 |
| 2 | First k | 85.5 | 93.5 | 93.1 | 2.0 / 2.0 | 40 |
| 2 | Random (10 draws) | 83.9 ± 0.6 | 92.4 ± 0.4 | 92.6 ± 0.3 | 2.0 / 2.0 | 38 |
| 4 | Heuristic (signed score) | 86.1 | 93.7 | 94.1 | 3.8 / 3.9 | 73 |
| 4 | Heuristic (absolute score) | 85.8 | 94.2 | 94.4 | 3.8 / 3.9 | 79 |
| 4 | First k | 86.1 | 93.8 | 93.5 | 3.8 / 3.9 | 74 |
| 4 | Random (10 draws) | 85.0 ± 0.3 | 93.6 ± 0.2 | 93.6 ± 0.4 | 3.8 / 3.9 | 71 |
| 6 | Heuristic (signed score) | 85.4 | 94.1 | 94.4 | 5.2 / 5.1 | 92 |
| 6 | Heuristic (absolute score) | 85.6 | 94.2 | 94.5 | 5.2 / 5.1 | 93 |
| 6 | First k | 85.8 | 93.7 | 94.0 | 5.2 / 5.1 | 91 |
| 6 | Random (10 draws) | 85.5 ± 0.5 | 93.8 ± 0.2 | 93.9 ± 0.4 | 5.2 / 5.1 | 90 |
| 6 | K=6 reporters (unpruned) | 87.2 | 93.5 | 94.1 | 4.7 / 4.7 | 80 |
| 10 | Heuristic (signed score) | 86.1 | 94.6 | 94.7 | 6.8 / 5.3 | 99 |
| 10 | Heuristic (absolute score) | 86.1 | 94.6 | 94.7 | 6.8 / 5.3 | 99 |
| 10 | First k | 85.7 | 94.2 | 94.4 | 6.8 / 5.3 | 98 |
| 10 | Random (10 draws) | 85.8 ± 0.1 | 94.4 ± 0.1 | 94.6 ± 0.1 | 6.8 / 5.3 | 98 |

## Paired differences, 4,096-token trees

Points on the pooled 900 evaluation prompts, with 95% bootstrap intervals; bold: the interval excludes 0.

| Comparison | k | ΔF1, 13 parameters | ΔAUROC, 13 | ΔF1, 29 parameters | ΔAUROC, 29 |
|---|---|---|---|---|---|
| Heuristic − random | 2 | +0.6 [-0.6, +1.8] | +0.2 [-0.6, +1.0] | **+2.5 [+1.3, +3.8]** | +0.6 [-0.2, +1.4] |
| Heuristic − random | 4 | +0.4 [-0.5, +1.2] | -0.1 [-0.5, +0.4] | **+1.1 [+0.2, +2.0]** | -0.0 [-0.5, +0.5] |
| Heuristic − random | 6 | +0.5 [-0.1, +1.1] | +0.3 [+0.0, +0.6] | -0.1 [-0.9, +0.7] | +0.3 [-0.0, +0.6] |
| Heuristic − random | 10 | +0.1 [-0.0, +0.2] | +0.1 [-0.0, +0.3] | +0.3 [-0.2, +0.7] | +0.2 [+0.0, +0.3] |
| Heuristic − first k | 2 | -0.2 [-1.7, +1.5] | -0.3 [-1.4, +0.9] | +0.9 [-0.7, +2.4] | -0.5 [-1.7, +0.7] |
| Heuristic − first k | 4 | +0.1 [-1.0, +1.3] | -0.5 [-1.2, +0.3] | +0.0 [-1.2, +1.2] | -0.2 [-0.9, +0.6] |
| Heuristic − first k | 6 | -0.1 [-0.6, +0.5] | +0.2 [-0.0, +0.4] | -0.4 [-1.3, +0.5] | +0.3 [+0.0, +0.7] |
| Heuristic − first k | 10 | +0.1 [+0.0, +0.4] | +0.1 [-0.0, +0.2] | +0.4 [+0.0, +1.0] | **+0.3 [+0.1, +0.6]** |
| Heuristic − no pruning | 2 | **-1.7 [-2.9, -0.5]** | **-1.8 [-2.8, -0.8]** | +0.2 [-0.7, +1.2] | **-1.5 [-2.4, -0.6]** |
| Heuristic − no pruning | 4 | -0.9 [-1.9, +0.1] | **-1.0 [-1.8, -0.3]** | -0.0 [-0.9, +0.8] | **-1.0 [-1.7, -0.3]** |
| Heuristic − no pruning | 6 | **-0.9 [-1.6, -0.2]** | -0.2 [-0.5, -0.0] | **-0.8 [-1.4, -0.2]** | **-0.5 [-0.9, -0.1]** |
| Heuristic − no pruning | 10 | -0.1 [-0.4, +0.0] | -0.0 [-0.0, +0.0] | +0.0 [+0.0, +0.0] | -0.0 [-0.1, +0.0] |
| K=6 reporters − heuristic | 6 | **+3.1 [+0.8, +5.5]** | -1.0 [-2.4, +0.3] | +1.9 [-0.7, +4.4] | -0.6 [-2.2, +1.0] |
| K=6 reporters − random | 6 | **+3.6 [+1.3, +5.9]** | -0.8 [-2.2, +0.7] | +1.7 [-0.9, +4.1] | -0.3 [-1.9, +1.3] |
| K=6 reporters − no pruning | 6 | +2.3 [-0.1, +4.6] | -1.3 [-2.7, +0.1] | +1.1 [-1.7, +3.6] | -1.0 [-2.6, +0.6] |

## 8,192-token trees, 13 parameters

| k | Selection | F1 | AUROC | AUPRC | Kept H / B | Size % |
|---|---|---|---|---|---|---|
| all | No pruning | 88.5 | 94.6 | 93.8 | 11.4 / 9.7 | 100 |
| 2 | Heuristic (signed score) | 88.4 | 93.5 | 93.4 | 2.0 / 2.0 | 23 |
| 2 | Heuristic (absolute score) | 88.6 | 93.3 | 93.0 | 2.0 / 2.0 | 30 |
| 2 | First k | 89.3 | 94.4 | 93.7 | 2.0 / 2.0 | 23 |
| 2 | Random (10 draws) | 86.9 ± 1.1 | 93.0 ± 0.6 | 93.1 ± 0.4 | 2.0 / 2.0 | 22 |
| 4 | Heuristic (signed score) | 89.0 | 93.8 | 93.2 | 3.9 / 4.0 | 44 |
| 4 | Heuristic (absolute score) | 89.5 | 94.1 | 93.7 | 3.9 / 4.0 | 52 |
| 4 | First k | 89.8 | 94.9 | 94.2 | 3.9 / 4.0 | 44 |
| 4 | Random (10 draws) | 87.6 ± 0.7 | 93.6 ± 0.4 | 93.3 ± 0.3 | 4.0 / 4.0 | 42 |
| 6 | Heuristic (signed score) | 89.4 | 93.8 | 93.1 | 5.8 / 5.9 | 62 |
| 6 | Heuristic (absolute score) | 89.4 | 94.2 | 93.7 | 5.8 / 5.9 | 70 |
| 6 | First k | 89.5 | 94.5 | 93.7 | 5.8 / 5.9 | 63 |
| 6 | Random (10 draws) | 88.5 ± 0.5 | 93.9 ± 0.2 | 93.3 ± 0.3 | 5.8 / 5.9 | 61 |
| 10 | Heuristic (signed score) | 88.9 | 94.1 | 93.5 | 8.9 / 9.1 | 92 |
| 10 | Heuristic (absolute score) | 89.1 | 94.5 | 93.7 | 8.9 / 9.1 | 94 |
| 10 | First k | 88.7 | 94.4 | 93.6 | 8.9 / 9.1 | 91 |
| 10 | Random (10 draws) | 88.9 ± 0.3 | 94.4 ± 0.1 | 93.6 ± 0.2 | 8.9 / 9.1 | 90 |

## 8,192-token trees, 29 parameters

| k | Selection | F1 | AUROC | AUPRC | Kept H / B | Size % |
|---|---|---|---|---|---|---|
| all | No pruning | 87.7 | 93.5 | 92.3 | 11.4 / 9.7 | 100 |
| 2 | Heuristic (signed score) | 86.3 | 93.0 | 93.5 | 2.0 / 2.0 | 23 |
| 2 | Heuristic (absolute score) | 87.3 | 93.1 | 93.6 | 2.0 / 2.0 | 30 |
| 2 | First k | 86.2 | 94.0 | 93.2 | 2.0 / 2.0 | 23 |
| 2 | Random (10 draws) | 83.6 ± 0.8 | 91.9 ± 0.5 | 92.7 ± 0.3 | 2.0 / 2.0 | 22 |
| 4 | Heuristic (signed score) | 86.3 | 93.1 | 93.8 | 3.9 / 4.0 | 44 |
| 4 | Heuristic (absolute score) | 86.6 | 93.2 | 93.9 | 3.9 / 4.0 | 52 |
| 4 | First k | 86.4 | 94.1 | 94.2 | 3.9 / 4.0 | 44 |
| 4 | Random (10 draws) | 84.4 ± 0.7 | 92.9 ± 0.3 | 93.5 ± 0.2 | 4.0 / 4.0 | 42 |
| 6 | Heuristic (signed score) | 86.5 | 93.3 | 94.1 | 5.8 / 5.9 | 62 |
| 6 | Heuristic (absolute score) | 86.7 | 93.4 | 94.1 | 5.8 / 5.9 | 70 |
| 6 | First k | 88.0 | 93.8 | 93.2 | 5.8 / 5.9 | 63 |
| 6 | Random (10 draws) | 84.9 ± 0.8 | 93.2 ± 0.3 | 93.7 ± 0.6 | 5.8 / 5.9 | 61 |
| 10 | Heuristic (signed score) | 87.4 | 93.4 | 92.2 | 8.9 / 9.1 | 92 |
| 10 | Heuristic (absolute score) | 87.7 | 93.4 | 92.2 | 8.9 / 9.1 | 94 |
| 10 | First k | 87.2 | 93.5 | 92.4 | 8.9 / 9.1 | 91 |
| 10 | Random (10 draws) | 86.5 ± 0.7 | 93.6 ± 0.1 | 93.2 ± 0.9 | 8.9 / 9.1 | 90 |

## Paired differences, 8,192-token trees

Points on the pooled 900 evaluation prompts, with 95% bootstrap intervals; bold: the interval excludes 0.

| Comparison | k | ΔF1, 13 parameters | ΔAUROC, 13 | ΔF1, 29 parameters | ΔAUROC, 29 |
|---|---|---|---|---|---|
| Heuristic − random | 2 | **+1.5 [+0.3, +2.9]** | +0.4 [-0.4, +1.2] | **+2.7 [+1.4, +4.0]** | **+1.0 [+0.2, +1.9]** |
| Heuristic − random | 4 | **+1.4 [+0.3, +2.5]** | +0.3 [-0.5, +0.9] | **+1.9 [+0.8, +2.9]** | +0.3 [-0.5, +1.0] |
| Heuristic − random | 6 | +0.9 [+0.0, +1.8] | -0.1 [-0.7, +0.4] | **+1.5 [+0.6, +2.5]** | +0.2 [-0.4, +0.7] |
| Heuristic − random | 10 | -0.0 [-0.6, +0.6] | -0.2 [-0.4, +0.0] | **+0.9 [+0.1, +1.8]** | -0.2 [-0.6, +0.3] |
| Heuristic − first k | 2 | -0.9 [-2.4, +0.6] | -1.0 [-2.2, +0.2] | +0.0 [-1.9, +2.0] | -1.1 [-2.4, +0.1] |
| Heuristic − first k | 4 | -0.8 [-1.9, +0.2] | **-1.0 [-1.8, -0.3]** | -0.1 [-1.5, +1.4] | -1.0 [-2.0, -0.0] |
| Heuristic − first k | 6 | -0.1 [-1.2, +0.9] | -0.6 [-1.4, +0.0] | -1.5 [-3.1, -0.0] | -0.5 [-1.5, +0.4] |
| Heuristic − first k | 10 | +0.2 [-0.6, +1.0] | -0.3 [-0.5, -0.0] | +0.2 [-0.6, +1.1] | -0.1 [-0.4, +0.2] |
| Heuristic − no pruning | 2 | -0.1 [-1.4, +1.2] | **-1.1 [-2.2, -0.2]** | -1.5 [-3.1, +0.1] | -0.5 [-1.8, +0.9] |
| Heuristic − no pruning | 4 | +0.4 [-0.6, +1.6] | -0.7 [-1.6, +0.0] | -1.5 [-3.1, +0.2] | -0.3 [-1.7, +1.0] |
| Heuristic − no pruning | 6 | +0.8 [-0.1, +1.9] | -0.7 [-1.5, +0.0] | -1.3 [-2.9, +0.4] | -0.1 [-1.2, +1.0] |
| Heuristic − no pruning | 10 | +0.3 [-0.1, +0.9] | -0.4 [-0.7, -0.0] | -0.3 [-1.0, +0.4] | -0.1 [-0.5, +0.3] |
