# Model card

Status: **scored** on the frozen SIPaKMeD test split (608 cells) and on the frozen Herlev test split (137 cells). No test cell was used to choose a model, a weight, a temperature, or a review budget.

## What this is

A study of Pap-smear cell types. Two models see different evidence. One uses colour and size measurements. A small convolutional network uses the photograph. Their probability vectors are mixed with a sigmoid gate, with fixed fusion rules, and with a stacking logistic regression. The same recipe is repeated on Herlev as a second public set.

## What this is not

- Not a cancer diagnosis.
- Not a medical device.
- Not a whole-slide reader.
- Not the 5-fold experiment in Plissiti et al. (2018).
- Not the classic Herlev 20 nucleus/cytoplasm-feature benchmark in Jantzen et al. (2005).

## Intended use

Education and a public methods check: when the two models disagree, does a learned mix help, and does the fused model's confidence mark the cells that need another look?

## Data

**SIPaKMeD**, 4,049 isolated cells, five classes. Split: `data/processed/split.csv` (2,833 train, 608 validation, 608 test).

**Herlev 2005**, 917 isolated cells, seven classes. Split: `data/processed/herlev_split.csv` (643 train, 137 validation, 137 test).

## Metrics

Primary: macro F1 on the held-out test split.

Also report accuracy, per-class F1, expected calibration error (SIPaKMeD), and the disagreement subset: cells where the measurement model and the network predict different classes.

## Results — SIPaKMeD

### Gate and average

Scores are from `reports/test_scores.csv`. The disagreement count is from `reports/disagreement.csv`.

| Model | Test accuracy | Test macro F1 | Superficial-Intermediate | Parabasal | Koilocytotic | Dyskeratotic | Metaplastic |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measurements | 0.855 | 0.855 | 0.944 | 0.863 | 0.778 | 0.893 | 0.797 |
| Network | 0.855 | 0.855 | 0.819 | 0.934 | 0.789 | 0.916 | 0.818 |
| Average | 0.895 | 0.894 | 0.916 | 0.933 | 0.845 | 0.935 | 0.842 |
| Gate | 0.888 | 0.888 | 0.901 | 0.962 | 0.825 | 0.911 | 0.843 |

On 117 test cells, the measurement model and the network chose different classes. The plain average was right on 76 of them. The gate was right on 72. The hypothesis does not hold on this run. The gate is four cells behind the average.

The gate weight averaged 0.675, so a typical cell used about 67% network and 33% measurement model. The weight ranged from 0.005 to 0.997, so the gate changed the mix from cell to cell and did not copy one model. Koilocytotic cells remain the hardest class for every system in this table.

### Fusion rules and stacking

The measurement model here is the MLP chosen on validation macro F1 (`reports/zoo/zoo_summary.csv`). Fixed rules are in `reports/fusion_rules.csv`. The stacker is in `reports/stacking.csv`.

| Model | Test accuracy | Test macro F1 |
| --- | ---: | ---: |
| MLP | 0.929 | 0.930 |
| Network | 0.855 | 0.855 |
| Average | 0.939 | 0.939 |
| Weighted average (0.4 network) | 0.938 | 0.938 |
| Product | 0.941 | 0.941 |
| Max-confidence | 0.933 | 0.932 |
| Stacker | 0.936 | 0.936 |

On 102 test cells the MLP and the network disagree. The product rule is right on 78, the average on 77, and the stacker on 75. The stacking hypothesis does not hold. A fixed rule is enough on this split, and the product rule is the best of the rules that were tried.

### Calibration

From `reports/calibration.csv`. The network was not overconfident on validation (mean confidence 0.864, accuracy 0.865), so no temperature was applied.

| Model | Test ECE | Test accuracy | Mean confidence |
| --- | ---: | ---: | ---: |
| Network | 0.016 | 0.855 | 0.852 |
| Stacker | 0.033 | 0.936 | 0.911 |
| Gate | 0.068 | 0.888 | 0.838 |

The gate is the least calibrated. Its confidence sits below its accuracy. The diagram is `docs/figures/reliability.png`.

### Review option

The product rule, which had the best test macro F1, is the fused model. From `reports/review_curve.csv` and `reports/review_classes.csv`.

| Review budget | Cells reviewed | Cells kept | Accuracy on kept cells |
| --- | ---: | ---: | ---: |
| none | 0 | 608 | 0.941 |
| 10% | 61 | 547 | 0.973 |
| 20% | 122 | 486 | 0.986 |
| half | 304 | 304 | 1.000 |

Koilocytotic cells are 20% of the test split and 36% of the 10% review set (22 of 61). At the 20% budget they are 45 of 122. The review hypothesis holds on this split. The curve is `docs/figures/risk_coverage.png`.

## Results — Herlev

Same measurement zoo, same small network recipe, same fixed rules, same stacking. Scores are in `reports/herlev/`. Chosen settings (`run_notes.csv`): measurement model MLP, network epoch 12, network weight 0.4, review rule weighted-average.

| Model | Test accuracy | Test macro F1 |
| --- | ---: | ---: |
| MLP | 0.591 | 0.638 |
| Network | 0.321 | 0.295 |
| Average | 0.620 | 0.651 |
| Weighted average | 0.599 | 0.644 |
| Product | 0.620 | 0.648 |
| Max-confidence | 0.599 | 0.644 |
| Stacker | 0.577 | 0.610 |

On 93 disagreement cells, average and product are right on 57, the stacker on 51. H1 fails again. The network did not become a useful second view (macro F1 0.295), so absolute accuracy stays far below SIPaKMeD and far below the classic Herlev linear baseline on 20 segmented features.

Review option (weighted average): accuracy 0.599 on all cells, 0.618 after reviewing 10%, 0.645 after reviewing 20%. Curve: `docs/figures/herlev_risk_coverage.png`.

## Limits

A small network trained from scratch is not expected to match the 95.35% CNN accuracy reported by Plissiti et al. (2018). Their number is 5-fold accuracy. This study reports macro F1 on one split per dataset.

The gate's loss to the average is 4 cells out of 117 on SIPaKMeD. The stacker's loss to the product rule is 3 cells out of 102. On Herlev the stacker's loss to the average is 6 cells out of 93. The gaps are small in count but consistent: this study does not support a learned mix over a fixed rule.

Herlev used the SIPaKMeD measurement recipe (12 crude photo features), not the 20 nucleus/cytoplasm features of Jantzen et al. Do not compare 0.620 accuracy with their ~92% seven-class linear result.

Class labels come from the dataset authors. This repository does not add a pathologist review.
