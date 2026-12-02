# Model card

Status: **scored once** on the frozen test split of 608 cells.

## What this is

A study of five Pap-smear cell types in SIPaKMeD. Two models see different evidence. Logistic regression uses colour and size measurements from the cell image. A small convolutional network uses the photograph. A sigmoid gate mixes their class probabilities.

## What this is not

- Not a cancer diagnosis.
- Not a medical device.
- Not a whole-slide reader.
- Not the 5-fold experiment in Plissiti et al. (2018).

## Intended use

Education and a public methods check: does a learned mix help on the cells where the two models disagree?

## Data

SIPaKMeD, 4,049 isolated cells, five classes. One stratified 70 / 15 / 15 split is saved in `data/processed/split.csv` (2,833 train, 608 validation, 608 test). The test split was used once.

## Metrics

Primary: macro F1 on the held-out test split.

Also report accuracy, per-class F1, and the disagreement subset: cells where the measurement model and the network predict different classes. On that subset, compare the gate with the fixed average.

## Results

Scores are from `reports/test_scores.csv`. The disagreement count is from `reports/disagreement.csv`.

| Model | Test accuracy | Test macro F1 | Superficial-Intermediate | Parabasal | Koilocytotic | Dyskeratotic | Metaplastic |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measurements | 0.855 | 0.855 | 0.944 | 0.863 | 0.778 | 0.893 | 0.797 |
| Network | 0.855 | 0.855 | 0.819 | 0.934 | 0.789 | 0.916 | 0.818 |
| Average | 0.895 | 0.894 | 0.916 | 0.933 | 0.845 | 0.935 | 0.842 |
| Gate | 0.888 | 0.888 | 0.901 | 0.962 | 0.825 | 0.911 | 0.843 |

On 117 test cells, the measurement model and the network chose different classes. The plain average was right on 76 of them. The gate was right on 72. The hypothesis does not hold on this run. The gate is four cells behind the average.

The gate weight averaged 0.675, so a typical cell used about 67% network and 33% measurement model. The weight ranged from 0.005 to 0.997, so the gate changed the mix from cell to cell and did not copy one model. Koilocytotic cells remain the hardest class.

## Limits

A small network trained from scratch is not expected to match the 95.35% CNN accuracy reported by Plissiti et al. (2018). Their number is 5-fold accuracy. This study reports macro F1 on one split.

The gate's loss to the average is 4 cells out of 117. That is enough to reject the hypothesis on this split. It is a small margin.

Class labels come from the dataset authors. This repository does not add a pathologist review.
