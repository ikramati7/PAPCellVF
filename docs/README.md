# Docs

- [`PLAN.md`](PLAN.md) — literature review, hypothesis, method, checks, and the two-week schedule
- [`FUSION_REVIEW.md`](FUSION_REVIEW.md) — the fusion extension and hypotheses H1 and H2
- [`MODEL_CARD.md`](MODEL_CARD.md) — claims, metrics, and the filled test results
- [`figures/`](figures/) — reliability diagram and the review curve

## Progress

The frozen split has been scored. The first comparison, the measurement zoo, the fixed fusion rules, stacking, the calibration check, and the review option are all in `reports/`.

The sigmoid gate does not beat the plain average: on 117 disagreement cells the average is right on 76 and the gate on 72. Test macro F1 is 0.894 for the average and 0.888 for the gate (`reports/test_scores.csv`, `reports/disagreement.csv`).

H1 does not hold. On 102 cells where the MLP and the network disagree, the product rule is right on 78 and the stacker on 75. The product rule is the best test result, macro F1 0.941.

H2 holds for the product rule. Keeping the most confident 90% of test cells raises accuracy from 0.941 to 0.973, and keeping 80% raises it to 0.986. Koilocytotic cells are over-represented in the review set.

The network was not overconfident on validation, so temperature scaling was not applied. Test expected calibration error is 0.016 for the network, 0.033 for the stacker, and 0.068 for the gate.

| Figure | File |
| --- | --- |
| Reliability | [`figures/reliability.png`](figures/reliability.png) |
| Review curve | [`figures/risk_coverage.png`](figures/risk_coverage.png) |

The paragraphs for H1 and H2 are in the repository [`README`](../README.md). The limits are in the model card.
