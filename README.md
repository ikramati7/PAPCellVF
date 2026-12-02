# SIPaKMeD gated fusion

**Research study — not a diagnosis.**

A measurement model and a small image network each assign a Pap-smear cell to one of five classes. A sigmoid gate mixes their answers. The question is whether that gate is better than either model, and better than a plain average, on the cells where the two models disagree.

The plan, literature review, and work schedule are in [`docs/PLAN.md`](docs/PLAN.md).

## Question

When a measurement model and a small image network disagree about a cervical cell, does a learned gate classify that cell better than either model alone, and better than a plain average of the two?

## Hypothesis

On test cells where the two models disagree, the gate is right more often than the fixed average. The gain should show most between classes that look alike, especially koilocytotic and metaplastic cells. If the gate always copies one model, the hypothesis fails, and that result is still reported.

## Dataset

SIPaKMeD (Plissiti et al., 2018): 4,049 isolated cervical cells from Pap-smear images. One stratified split is frozen in `data/processed/split.csv`: 2,833 train, 608 validation, 608 test. The images themselves are not in git. See [`data/README.md`](data/README.md).

| Class | Meaning | Images |
| --- | --- | ---: |
| Superficial-intermediate | Normal mature squamous cell | 831 |
| Parabasal | Normal cell from a deeper layer | 787 |
| Koilocytotic | Abnormal, linked to HPV, not cancer | 825 |
| Dyskeratotic | Abnormally keratinized, not cancer | 813 |
| Metaplastic | Benign metaplastic cell | 793 |

These labels are not cancer stages. The project does not diagnose cancer.

## Results

The four systems were scored once on the frozen test split. The gate does not beat the plain average.

| Model | Test accuracy | Test macro F1 |
| --- | ---: | ---: |
| Measurements | 0.855 | 0.855 |
| Network | 0.855 | 0.855 |
| Average | 0.895 | 0.894 |
| Gate | 0.888 | 0.888 |

On 117 test cells the measurement model and the network chose different classes. The average was right on 76. The gate was right on 72. The hypothesis does not hold on this run. The gate weight still moves, from 0.005 to 0.997 with a mean of 0.675, so the gate is not a copy of either model. Per-class scores and the limit of this gap are in [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md).

## Repository layout

| Path | Role |
| --- | --- |
| `docs/PLAN.md` | Literature review, method, checks, and the two-week schedule |
| `docs/MODEL_CARD.md` | What the study is allowed to claim |
| `scripts/prepare_split.py` | Class counts and the frozen split |
| `scripts/train_models.py` | Measurement model, network, average, and gate |
| `data/` | Local SIPaKMeD download (not committed) and `split.csv` |
| `reports/` | Test scores, disagreement table, and the gate confusion matrix |
| `tests/` | Checks that the package imports |

## References

1. Plissiti, M. E., Dimitrakopoulos, P., Sfikas, G., Nikou, C., Krikoni, O., & Charchanti, A. (2018). Sipakmed: A new dataset for feature and image based classification of normal and pathological cervical cells in Pap smear images. *IEEE International Conference on Image Processing (ICIP)*. https://doi.org/10.1109/ICIP.2018.8451588
2. Win, K. P., Kitjaidure, Y., Hamamoto, K., & Myo Aung, T. (2020). Computer-assisted screening for cervical cancer using digital image processing of Pap smear images. *Applied Sciences, 10*(5), 1800. https://doi.org/10.3390/app10051800
3. Manna, A., Kundu, R., Kaplun, D., Sinitca, A., & Sarkar, R. (2021). A fuzzy rank-based ensemble of CNN models for classification of cervical cytology. *Scientific Reports, 11*, 14538. https://doi.org/10.1038/s41598-021-93783-8

## Disclaimer

Research and education only. **Not** a medical device. **Not** for diagnosis or treatment decisions. SIPaKMeD stays under its original terms. Do not commit the images.

## License

MIT (code). The dataset remains under its original terms.
