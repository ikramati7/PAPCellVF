# SIPaKMeD gated fusion

**Research study — not a diagnosis.**

A measurement model and a small image network each assign a Pap-smear cell to one of five classes. The study asks whether mixing the two answers is better than either model alone: first with a sigmoid gate, then with fixed fusion rules and a stacking model.

The plan and the literature review are in [`docs/PLAN.md`](docs/PLAN.md). The fusion extension is in [`docs/FUSION_REVIEW.md`](docs/FUSION_REVIEW.md).

## Question

When a measurement model and a small image network disagree about a cervical cell, does a learned mix classify that cell better than either model alone, and better than a fixed rule?

## Hypothesis

On test cells where the two models disagree, a learned mix (the sigmoid gate, and later a stacking model) is right more often than a fixed combination. The gain should show most between classes that look alike, especially koilocytotic and metaplastic cells. If a learned mix does no better than a fixed rule, that result is still reported.

## Dataset

SIPaKMeD (Plissiti et al., 2018): 4,049 isolated cervical cells from Pap-smear images. One stratified split is frozen in `data/processed/split.csv`: 2,833 train, 608 validation, 608 test.

| Class | Meaning | Images |
| --- | --- | ---: |
| Superficial-intermediate | Normal mature squamous cell | 831 |
| Parabasal | Normal cell from a deeper layer | 787 |
| Koilocytotic | Abnormal, linked to HPV, not cancer | 825 |
| Dyskeratotic | Abnormally keratinized, not cancer | 813 |
| Metaplastic | Benign metaplastic cell | 793 |

These labels are not cancer stages. The project does not diagnose cancer.

## Results

Scores below are from the current files in `reports/`. Macro F1 is the average of the five per-class F1 scores.

### Gate against the plain average

The first comparison uses logistic regression on colour and size measurements, the small image network, their average, and a sigmoid gate. The gate does not win.

| Model | Test accuracy | Test macro F1 |
| --- | ---: | ---: |
| Measurements | 0.855 | 0.855 |
| Network | 0.855 | 0.855 |
| Average | 0.895 | 0.894 |
| Gate | 0.888 | 0.888 |

On 117 test cells the measurement model and the network chose different classes. The average was right on 76. The gate was right on 72. The first hypothesis does not hold on this run: the gate is four cells behind the average. The gate weight still moves, from 0.005 to 0.997, with a mean of 0.675, so a typical cell uses about two thirds network and one third measurements. The gate is not a copy of either model. The full per-class table is in [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md).

### H1. Stacking against the fixed rules

The measurement model in this comparison is the small MLP from the model zoo, the best of the six families on validation macro F1. Fixed rules and a stacking logistic regression were then applied to the MLP and the network. The stacker was trained on the validation cells only.

On the 102 test cells where the MLP and the network disagree, the stacker is right on 75, the plain average on 77, and the product rule on 78. The stacker does beat the MLP alone, which is right on 71 of those cells. It does not beat the fixed rules. On the full test split the product rule reaches accuracy 0.941 and macro F1 0.941 (572 of 608 cells). The stacker reaches 0.936 and 0.936. On this split a fixed rule is enough, and the product rule is the best of them, one cell ahead of the plain average on the disagreement set.

| Model | Test accuracy | Test macro F1 |
| --- | ---: | ---: |
| MLP | 0.929 | 0.930 |
| Network | 0.855 | 0.855 |
| Average | 0.939 | 0.939 |
| Weighted average | 0.938 | 0.938 |
| Product | 0.941 | 0.941 |
| Max-confidence | 0.933 | 0.932 |
| Stacker | 0.936 | 0.936 |

### Calibration

Expected calibration error uses ten equal-width bins of the top-class probability. On the validation split the network's mean confidence is 0.864 and its accuracy is 0.865, so it is not overconfident. Temperature scaling was not applied. On the test split the expected calibration error is 0.016 for the network, 0.033 for the stacker, and 0.068 for the gate. The gate's mean confidence is 0.838 against an accuracy of 0.888, so it is the least reliable of the three: it is right more often than its confidence says. The diagram is [`docs/figures/reliability.png`](docs/figures/reliability.png).

### H2. Review option

The fused model here is the product rule. Cells are sorted by its top probability, and the least confident cells are the ones marked for review. The 10% and 20% budgets were fixed before the test curve was drawn.

Accuracy on the kept cells rises as that budget grows. All 608 test cells: accuracy 0.941. After setting aside the least confident 61 cells (10%), the other 547 are at accuracy 0.973. After setting aside 122 cells (20%), the other 486 are at accuracy 0.986. The most confident half, 304 cells, is entirely correct. The curve is a staircase rather than a straight line, and it climbs as more uncertain cells are removed. The plot is [`docs/figures/risk_coverage.png`](docs/figures/risk_coverage.png).

The reviewed cells concentrate on koilocytotic cells. That class is 124 of 608 test cells (20%), but 22 of the 61 cells in the 10% review set (36%) and 45 of the 122 cells in the 20% review set (37%). Metaplastic cells are only mildly over-represented (13 of 61, and 27 of 122). Parabasal cells are rarely marked for review (4 of 61). The model's confidence is informative on this split, and the hard class in the confusion matrix is the class sent to review.

## Repository layout

| Path | Role |
| --- | --- |
| `docs/PLAN.md` | Literature review, method, checks, and the two-week schedule |
| `docs/FUSION_REVIEW.md` | The fusion extension and the two hypotheses |
| `docs/MODEL_CARD.md` | What the study is allowed to claim |
| `docs/figures/` | Reliability diagram and the review curve |
| `scripts/` | Split, training, model zoo, fusion rules, stacking, calibration, review |
| `data/` | SIPaKMeD download (not committed) and the frozen split |
| `reports/` | Scores, probability files, and the two plots |
| `tests/` | Checks that the split and the class counts stay valid |

## References

1. Plissiti, M. E., Dimitrakopoulos, P., Sfikas, G., Nikou, C., Krikoni, O., & Charchanti, A. (2018). Sipakmed: A new dataset for feature and image based classification of normal and pathological cervical cells in Pap smear images. *IEEE International Conference on Image Processing (ICIP)*. https://doi.org/10.1109/ICIP.2018.8451588
2. Win, K. P., Kitjaidure, Y., Hamamoto, K., & Myo Aung, T. (2020). Computer-assisted screening for cervical cancer using digital image processing of Pap smear images. *Applied Sciences, 10*(5), 1800. https://doi.org/10.3390/app10051800
3. Manna, A., Kundu, R., Kaplun, D., Sinitca, A., & Sarkar, R. (2021). A fuzzy rank-based ensemble of CNN models for classification of cervical cytology. *Scientific Reports, 11*, 14538. https://doi.org/10.1038/s41598-021-93783-8

## Disclaimer

Research and education only. **Not** a medical device. **Not** for diagnosis or treatment decisions. SIPaKMeD stays under its original terms. Do not commit the images.

## License

MIT (code). The dataset remains under its original terms.
