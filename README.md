# PAPCellVF

**Pap Cell View Fusion** — research study, not a diagnosis.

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

### Second dataset: Herlev

The same fusion recipe was repeated on the public Herlev 2005 set (Jantzen et al.): 917 cells, seven classes, frozen split in `data/processed/herlev_split.csv` (643 train, 137 validation, 137 test). This is a protocol check, not the classic Herlev 20 nucleus/cytoplasm-feature benchmark.

Scripts: `scripts/prepare_herlev.py`, `scripts/herlev_study.py`. Scores: `reports/herlev/`.

| Model | Test accuracy | Test macro F1 |
| --- | ---: | ---: |
| MLP | 0.591 | 0.638 |
| Network | 0.321 | 0.295 |
| Average | 0.620 | 0.651 |
| Weighted average | 0.599 | 0.644 |
| Product | 0.620 | 0.648 |
| Max-confidence | 0.599 | 0.644 |
| Stacker | 0.577 | 0.610 |

On 93 test cells where the MLP and the network disagree, the average and the product rule are right on 57, and the stacker on 51. **H1 fails again:** the learned stacker does not beat the fixed rules.

The image network barely learned on this small seven-class set (macro F1 0.295), so fusion stays close to the MLP. Absolute accuracy is much lower than on SIPaKMeD; that is expected for this protocol and is not a claim against published Herlev 20-feature results (~92% for seven classes in Jantzen/Norup).

**H2 holds weakly.** Validation chose the weighted average for the review curve. Accuracy rises from 0.599 on all 137 test cells to 0.618 after reviewing 10%, and to 0.645 after reviewing 20%. The plot is [`docs/figures/herlev_risk_coverage.png`](docs/figures/herlev_risk_coverage.png).

## Bottom line

On both public sets, a **fixed** fusion rule was enough. The learned stacker did not win. The review option raised accuracy on the kept cells. This repository reports that comparison with its limits. It does not claim a screening test.

## How to reproduce

Use any Python 3.10+ environment with the dependencies in `pyproject.toml` (and `torch` for the network steps). Example:

```text
cd /path/to/PAPCellVF
python -m pip install -e ".[train,dev]"

# SIPaKMeD (put isolated-cell images under data/raw/ first)
python scripts/prepare_split.py
python scripts/train_models.py
python scripts/model_zoo.py
python scripts/fusion_rules.py
python scripts/stacking.py
python scripts/calibration.py
python scripts/review_option.py

# Herlev (download smear2005.zip into data/raw/ first)
python scripts/prepare_herlev.py
python scripts/herlev_study.py
```

Dataset download notes are in [`data/README.md`](data/README.md). Do not commit the raw images.

Trained network weights (`*.pt`) are **not** shipped in this repository. The CSV scores and probability files under `reports/` are enough to read the published tables. To regenerate weights, run `scripts/train_models.py` and `scripts/herlev_study.py`.

## Repository layout

| Path | Role |
| --- | --- |
| `docs/PLAN.md` | Literature review, method, checks, and the two-week schedule |
| `docs/FUSION_REVIEW.md` | The fusion extension and the two hypotheses |
| `docs/MODEL_CARD.md` | What the study is allowed to claim |
| `docs/figures/` | Reliability and review plots (SIPaKMeD and Herlev) |
| `scripts/` | Split, training, zoo, fusion, stacking, calibration, review, Herlev |
| `src/papcellvf/` | Installable package (`pip install -e .`) |
| `data/` | Downloads (not committed) and frozen splits |
| `reports/` | SIPaKMeD scores and plots |
| `reports/herlev/` | Herlev scores and review plot |
| `tests/` | Package smoke check |
| `.github/workflows/ci.yml` | Pytest on push and pull request |

## References

1. Plissiti, M. E., Dimitrakopoulos, P., Sfikas, G., Nikou, C., Krikoni, O., & Charchanti, A. (2018). Sipakmed: A new dataset for feature and image based classification of normal and pathological cervical cells in Pap smear images. *IEEE International Conference on Image Processing (ICIP)*. https://doi.org/10.1109/ICIP.2018.8451588
2. Win, K. P., Kitjaidure, Y., Hamamoto, K., & Myo Aung, T. (2020). Computer-assisted screening for cervical cancer using digital image processing of Pap smear images. *Applied Sciences, 10*(5), 1800. https://doi.org/10.3390/app10051800
3. Manna, A., Kundu, R., Kaplun, D., Sinitca, A., & Sarkar, R. (2021). A fuzzy rank-based ensemble of CNN models for classification of cervical cytology. *Scientific Reports, 11*, 14538. https://doi.org/10.1038/s41598-021-93783-8
4. Jantzen, J., Norup, J., Dounias, G., & Bjerregaard, B. (2005). Pap-smear benchmark data for pattern classification. *Proc. NiSIS*. Herlev data: https://mde-lab.aegean.gr/index.php/downloads/

## Disclaimer

Research and education only. **Not** a medical device. **Not** for diagnosis or treatment decisions. SIPaKMeD and Herlev stay under their original terms. Do not commit the images.

## License

MIT (code). The datasets remain under their original terms.
