# Docs

- [`PLAN.md`](PLAN.md) — literature review, hypothesis, method, checks, and the two-week schedule
- [`MODEL_CARD.md`](MODEL_CARD.md) — claims, metrics, and the filled test results
- [`figures/`](figures/) — plots, added when a figure is part of a result

## Progress

The frozen split has been scored once. The test scores are in [`../reports/test_scores.csv`](../reports/test_scores.csv). The disagreement count is in [`../reports/disagreement.csv`](../reports/disagreement.csv).

| Model | Test accuracy | Test macro F1 |
| --- | ---: | ---: |
| Measurements | 0.855 | 0.855 |
| Network | 0.855 | 0.855 |
| Average | 0.895 | 0.894 |
| Gate | 0.888 | 0.888 |

On 117 test cells the two models disagreed. The average was right on 76. The gate was right on 72. The hypothesis does not hold on this run. The full table and the limit of that gap are in the model card.
