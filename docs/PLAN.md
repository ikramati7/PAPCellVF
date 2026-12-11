# Plan, literature review, and work

PAPCellVF. Two weeks. One frozen split. GitHub repository: [ikramati7/PAPCellVF](https://github.com/ikramati7/PAPCellVF).

## 1. What SIPaKMeD is

SIPaKMeD is a public set of Pap-smear photographs from Plissiti and colleagues (2018). It contains 4,049 pictures of single cervical cells, cropped from 966 slide fields. Expert cytologists assigned each cell to one of five classes and outlined the nucleus and the cytoplasm.

| Class | What it is | Images |
| --- | --- | ---: |
| Superficial-intermediate | Normal mature squamous cell | 831 |
| Parabasal | Normal cell from a deeper layer | 787 |
| Koilocytotic | Abnormal cell linked to HPV, not cancer | 825 |
| Dyskeratotic | Abnormally keratinized cell, not cancer | 813 |
| Metaplastic | Benign metaplastic cell | 793 |

The dataset is used in cervical-screening research. None of the five classes is labeled cancer. A model trained here sorts these cell types. It does not diagnose cancer.

The older public single-cell set, Herlev, has 917 images. SIPaKMeD was released so methods could be compared on the same cells.

## 2. Question

When a measurement model and a small image network disagree about a cervical cell, does a learned gate classify that cell better than either model alone, and better than a plain average of the two?

A **measurement model** does not see the photograph as a photograph. Nucleus area, cytoplasm area, their ratio, mean colour, and a simple texture number become one row. Logistic regression learns the class from those numbers.

A **small image network** receives the cell photograph. It is a short convolutional network: a few convolution layers, pooling, and a final layer with five class scores. It is not a large pretrained network.

## 3. Hypothesis

On the test cells where the two models disagree, the sigmoid gate is right more often than the fixed average. The gain should show most between classes that look alike, especially koilocytotic and metaplastic cells.

If the gate weight sits on 0 or 1 for almost every cell, the gate did not learn a mix, and the hypothesis fails. That result is still reported.

## 4. Literature review

Pap screening reads cervical cells for changes that can come before cancer. Readers do not always agree, so several groups have trained models to assign a cell to a known class.

Plissiti et al. (2018) built SIPaKMeD and set the reference with 5-fold accuracy. An SVM on nucleus features reached 83.45% ± 1.53. An SVM on cytoplasm features reached 91.68% ± 0.98. A VGG-style network on the raw 80×80 image reached 95.35% ± 0.42. Koilocytotic cells were the hardest class. The image network beat the hand-built features.

Win et al. (2020) segmented nucleus and cytoplasm, selected shape, texture, and colour features, and combined linear discriminant analysis, an SVM, k-nearest neighbours, boosted trees, and bagged trees by voting. On SIPaKMeD they reported 94.09% accuracy for five classes and 98.27% for a normal-versus-abnormal split.

Manna et al. (2021) fused three large pretrained networks: Inception v3, Xception, and DenseNet-169. A fuzzy rank uses each network’s confidence, so the weight is not fixed in advance. On SIPaKMeD they reported 95.43% accuracy for five classes and 98.55% for two classes. This is the closest published fusion: the final call depends on how sure each model is.

Those papers aim at a high accuracy with 5-fold cross-validation. This study asks a narrower question. The two models see different evidence, measurements versus pixels. The mix is a sigmoid gate. The result that matters is the subset of cells where the two models disagree.

There is no official locked test set. Plissiti et al. (2018) is a sanity range, not a score to beat. This study uses one held-out split, and the main number is macro F1, so the scores are not the same experiment as their 5-fold accuracy.

### References

1. Plissiti, M. E., Dimitrakopoulos, P., Sfikas, G., Nikou, C., Krikoni, O., & Charchanti, A. (2018). Sipakmed: A new dataset for feature and image based classification of normal and pathological cervical cells in Pap smear images. *IEEE International Conference on Image Processing (ICIP)*. https://doi.org/10.1109/ICIP.2018.8451588
2. Win, K. P., Kitjaidure, Y., Hamamoto, K., & Myo Aung, T. (2020). Computer-assisted screening for cervical cancer using digital image processing of Pap smear images. *Applied Sciences, 10*(5), 1800. https://doi.org/10.3390/app10051800
3. Manna, A., Kundu, R., Kaplun, D., Sinitca, A., & Sarkar, R. (2021). A fuzzy rank-based ensemble of CNN models for classification of cervical cytology. *Scientific Reports, 11*, 14538. https://doi.org/10.1038/s41598-021-93783-8

## 5. How the question is answered

Freeze one stratified split: about 70% train, 15% validation, and 15% test. Every class appears in each part. Save the file names in `data/processed/split.csv` and do not shuffle them again.

Train four systems on that split:

1. **Measurements.** Logistic regression on the measurement table. Choose its regularisation on the validation set.
2. **Network.** The small convolutional network. Choose the learning rate and the epoch count on the validation loss.
3. **Average.** The mean of the two probability vectors.
4. **Gate.** A sigmoid gate reads a few measurements from the cell and outputs a weight between 0 and 1. The final probability is `weight × network + (1 − weight) × measurements`.

Run the test set once. For each system, save accuracy, macro F1, and F1 for each class. Save a confusion matrix for the network and for the gate.

The claim check uses only the test cells where the measurement model and the network predict different classes. On that subset, count how often the gate is right and how often the average is right. Plot the gate weight.

## 6. Checks

Do these before trusting a score.

- The download has 4,049 images and the five class counts in the table above.
- About ten images from each class match their labels.
- No file name appears in two splits.
- Augmentation, if used, is applied only to the training images.
- The test set is not used to choose a learning rate, a threshold, or the number of epochs.
- A model that always predicts the largest class scores about 21% accuracy. Every real model has to land well above that.
- A useful measurement model should sit toward the feature-based results in Plissiti et al., roughly the low 80s to the low 90s if the features are good. A small network trained from scratch can sit below their 95.35% CNN. A score near 21% means the features, the labels, or the split are wrong.
- Errors should concentrate on koilocytotic cells and on classes that look alike. Errors spread across every class mean the pipeline is wrong.
- If the gate weight is almost always 0 or 1, write that the gate copied one model.

## 7. Outputs

- `data/processed/split.csv`
- Four test scores, with macro F1 as the main number
- Confusion matrices
- A plot of the gate weight
- A table for the disagreement subset: gate versus average
- `reports/metrics.json`
- A README paragraph that states whether the hypothesis held

## 8. Two-week schedule

| Days | Work | Done when |
| --- | --- | --- |
| 1–2 | Download SIPaKMeD, confirm the class counts, check ten images per class, write `split.csv` | Counts are 831, 787, 825, 813, 793 |
| 3–4 | Build the measurement table and train logistic regression | Validation macro F1 is saved |
| 5–7 | Train the small network and stop it with the validation loss | The chosen epoch is recorded |
| 8–9 | Add the average and the gate. Run all four on the test set once | Four macro-F1 numbers are saved |
| 10–11 | Confusion matrices, disagreement table, gate-weight plot | The hypothesis is answered in one paragraph |
| 12–14 | Clean the code, fill the model card, push the repository | A visitor can open [PAPCellVF](https://github.com/ikramati7/PAPCellVF), see the question, the scores, and the limit |

## 9. What this study does not claim

It does not claim a new state-of-the-art accuracy. It does not claim a screening test. On this SIPaKMeD split the gate did not beat the plain average. The fusion extension and the Herlev repeat are documented in `docs/FUSION_REVIEW.md` and the repository README: stacking also failed to beat fixed rules on both sets.
