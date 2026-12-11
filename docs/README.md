# Docs

- [`PLAN.md`](PLAN.md) — literature review, hypothesis, method, checks, and the two-week schedule
- [`FUSION_REVIEW.md`](FUSION_REVIEW.md) — the fusion extension and hypotheses H1 and H2
- [`MODEL_CARD.md`](MODEL_CARD.md) — claims, metrics, and the filled test results (SIPaKMeD and Herlev)
- [`figures/`](figures/) — reliability and review plots

## Progress

The frozen SIPaKMeD split has been scored. The measurement zoo, fixed fusion rules, stacking, calibration, and review option are in `reports/`. The same fusion recipe was repeated on Herlev; scores are in `reports/herlev/`.

The sigmoid gate does not beat the plain average: on 117 disagreement cells the average is right on 76 and the gate on 72. Test macro F1 is 0.894 for the average and 0.888 for the gate.

**H1 does not hold** on SIPaKMeD or Herlev. On SIPaKMeD, on 102 cells where the MLP and the network disagree, the product rule is right on 78 and the stacker on 75 (best test macro F1 0.941). On Herlev, on 93 disagreement cells, the average and product are right on 57 and the stacker on 51 (best test macro F1 0.651).

**H2 holds** on SIPaKMeD (product rule: 0.941 → 0.973 → 0.986) and holds weakly on Herlev (weighted average: 0.599 → 0.618 → 0.645).

The network was not overconfident on SIPaKMeD validation, so temperature scaling was not applied. Test ECE: network 0.016, stacker 0.033, gate 0.068.

| Figure | Dataset | File |
| --- | --- | --- |
| Reliability | SIPaKMeD | [`figures/reliability.png`](figures/reliability.png) |
| Review curve | SIPaKMeD | [`figures/risk_coverage.png`](figures/risk_coverage.png) |
| Review curve | Herlev | [`figures/herlev_risk_coverage.png`](figures/herlev_risk_coverage.png) |

The full narrative is in the repository [`README`](../README.md). Limits are in the model card.
