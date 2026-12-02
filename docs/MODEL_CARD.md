# Model card

Status: **scored** on the frozen split of 608 test cells. The fusion extension used that same split. No test cell was used to choose a model, a weight, or a temperature.

## What this is

A study of five Pap-smear cell types in SIPaKMeD. Two models see different evidence. One uses colour and size measurements. A small convolutional network uses the photograph. Later runs mix those two probability vectors with a sigmoid gate, with fixed fusion rules, and with a stacking logistic regression.

## What this is not

- Not a cancer diagnosis.
- Not a medical device.
- Not a whole-slide reader.
- Not the 5-fold experiment in Plissiti et al. (2018).

## Intended use

Education and a public methods check: when the two models disagree, does a learned mix help, and does the fused model's confidence mark the cells that need another look?

## Data

SIPaKMeD, 4,049 isolated cells, five classes. One stratified 70 / 15 / 15 split is saved in `data/processed/split.csv` (2,833 train, 608 validation, 608 test).

## Metrics

Primary: macro F1 on the held-out test split.

Also report accuracy, per-class F1, expected calibration error, and the disagreement subset: cells where the measurement model and the network predict different classes.

## Results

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

Koilocytotic cells are 20% of the test split and 36% of the 10% review set (22 of 61). At the 20% budget they are 45 of 122. The review hypothesis holds on this split: accuracy on the kept cells rises, and the cells marked for review concentrate on the hard class. The curve is `docs/figures/risk_coverage.png`.

## Limits

A small network trained from scratch is not expected to match the 95.35% CNN accuracy reported by Plissiti et al. (2018). Their number is 5-fold accuracy. This study reports macro F1 on one split.

The gate's loss to the average is 4 cells out of 117. The stacker's loss to the product rule is 3 cells out of 102, and one point of macro F1 on the full test split. Both gaps are small. They are large enough that this split does not support a learned mix over a fixed rule.

The review curve is the same test split. The 10% and 20% budgets were set in `scripts/review_option.py` before that curve was read. A second dataset, such as Herlev, is outside this study.

Class labels come from the dataset authors. This repository does not add a pathologist review.
