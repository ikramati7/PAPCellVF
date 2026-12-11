# Fusion review: which fusion rule wins?

Seven-day extension of the SIPaKMeD gated-fusion study.
Research study, not a diagnosis.

## 1. Where the first study ended

The frozen split, the measurement logistic regression, the small
convolutional network, the plain average, and the sigmoid gate are done
(`scripts/train_models.py`). The gate did **not** beat the plain average
on the test cells where the two models disagree. The plan said to report
that result, and it stands.

The gate is one scalar per cell. A plain average is zero learned
parameters. Between those two extremes sit the fusion rules that this
extension compares.

## 2. Short literature review

Plissiti et al. (2018) built SIPaKMeD and set the reference numbers.
An SVM on nucleus features reached 83.45% accuracy, an SVM on cytoplasm
features reached 91.68%, and a VGG-style network on the raw image
reached 95.35%. Pixels beat hand-built features on their experiment.

Win et al. (2020) fused classical models: linear discriminant analysis,
an SVM, k-nearest neighbours, boosted trees, and bagged trees, combined
by voting on hand-crafted features. They reported 94.09% on five
classes. Their fusion stays inside one view of the cell: measurements.

Manna et al. (2021) fused three large pretrained networks, Inception v3,
Xception, and DenseNet-169, with a fuzzy rank rule that weights each
network by its confidence. They reported 95.43%. Their fusion stays
inside the other view: three networks that all read pixels.

The open cell in that table is the heterogeneous case: one model that
reads measurements and one model that reads pixels, fused by several
rules, compared on the cells where the two views disagree. This
extension fills that cell on one frozen split.

## 3. Hypotheses

H1. A stacking meta-learner (logistic regression on the ten class
probabilities) is at least as good as the sigmoid gate and better than
the fixed rules, on the test cells where the measurement model and the
network disagree. The gate can only say "how much network"; the stacker
can say "trust the network for this class, the measurements for that
class".

H2. A review option raises accuracy on the kept cells: when the fused
model marks its least-confident cells as "needs review", the accuracy on
the remaining cells rises smoothly as the review budget grows. The
reviewed cells should concentrate on the classes the confusion matrix
already shows as hard, especially koilocytotic.

If H1 fails, the report says the fixed average is enough on this split.
If H2 fails, the report says the model's confidence is not informative.
Both outcomes are published in the README.

## 4. Protocol

- The split is the frozen one: `data/processed/split.csv`. Nothing is
  reshuffled.
- Every choice (hyperparameter, fusion weight, review threshold) is made
  on the validation part only.
- The test part is scored once, after the choices are frozen.
- The main number is macro F1. The main subset is the disagreement set:
  test cells where the best measurement model and the network predict
  different classes.
- A model that always predicts the largest class scores about 21%
  accuracy. Every reported number must sit well above that line.

## 5. Experiments

1. **Measurement zoo** (`scripts/model_zoo.py`). Six classical families
   on the same measurement table: logistic regression, SVM, random
   forest, gradient boosting, k-nearest neighbours, and a small MLP.
   Each family's small hyperparameter is chosen on validation macro F1.
   The best measurement model is chosen the same way.
2. **Fixed fusion rules**. Plain average, weighted average (weight tuned
   on validation), product rule, and max-confidence rule, applied to the
   best measurement model and the network.
3. **Learned fusion**. The sigmoid gate from the first study, and a
   stacking logistic regression on the ten probabilities.
4. **Calibration check**. Reliability of the network, the gate, and the
   stacker, with expected calibration error. Temperature scaling if the
   network is overconfident.
5. **Review option**. Sort test cells by the fused model's top
   probability. Plot accuracy on kept cells against the kept fraction.
   Report which classes fall into "needs review".

## 6. Metrics and outputs

- `reports/zoo/zoo_validation.csv` and `reports/zoo/zoo_summary.csv`
- `reports/fusion_rules.csv` for rules 2 and 3
- `reports/reliability.png` for the calibration check
- `reports/risk_coverage.png` for the review option
- One README paragraph per hypothesis

## 7. Second dataset (Herlev) — done

The same fusion recipe was run on Herlev 2005 (`scripts/prepare_herlev.py`,
`scripts/herlev_study.py`, scores in `reports/herlev/`). Stacking did **not**
win there either: on 93 disagreement cells the average and product rule are
right on 57 and the stacker on 51. Absolute accuracy is lower (best macro F1
0.651) because the small network barely learned. The review option still
raises accuracy weakly (0.599 → 0.645 at 20% reviewed). Full numbers are in
the repository README and the model card.

## 8. What this study does not claim

It does not claim a state-of-the-art accuracy, and it does not claim a
screening test. Stacking did not win on SIPaKMeD or on Herlev. The
publishable claim is the comparison itself: on both sets a fixed rule was
enough, and the review option raised accuracy on the kept cells.

## References

1. Plissiti, M. E., Dimitrakopoulos, P., Sfikas, G., Nikou, C.,
   Krikoni, O., & Charchanti, A. (2018). Sipakmed: A new dataset for
   feature and image based classification of normal and pathological
   cervical cells in Pap smear images. *ICIP*.
   https://doi.org/10.1109/ICIP.2018.8451588
2. Win, K. P., Kitjaidure, Y., Hamamoto, K., & Myo Aung, T. (2020).
   Computer-assisted screening for cervical cancer using digital image
   processing of Pap smear images. *Applied Sciences, 10*(5), 1800.
   https://doi.org/10.3390/app10051800
3. Manna, A., Kundu, R., Kaplun, D., Sinitca, A., & Sarkar, R. (2021).
   A fuzzy rank-based ensemble of CNN models for classification of
   cervical cytology. *Scientific Reports, 11*, 14538.
   https://doi.org/10.1038/s41598-021-93783-8
