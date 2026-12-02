"""Day 4: stacking logistic regression on the ten class probabilities.

Does not retrain the MLP or the image network.
Does not look at the photographs again.

For each cell, glue:
  5 MLP probabilities  +  5 network probabilities  =  10 numbers.
Train a logistic regression on the VALIDATION cells only.
Score the TEST cells once.

Also scores MLP, network, and the product rule on the same test cells
so you can compare.

Run:
    conda activate practice_ai
    cd /data_sde/ikrame/SIPaKMeD
    python scripts/stacking.py
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
ZOO = ROOT / "reports" / "zoo"
OUT = ROOT / "reports"
CLASSES = [
    "Superficial-Intermediate",
    "Parabasal",
    "Koilocytotic",
    "Dyskeratotic",
    "Metaplastic",
]
SEED = 42


def per_class_f1(labels: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    scores = []
    for class_index in range(len(CLASSES)):
        true_positive = int(((predicted == class_index) & (labels == class_index)).sum())
        false_positive = int(((predicted == class_index) & (labels != class_index)).sum())
        false_negative = int(((predicted != class_index) & (labels == class_index)).sum())
        precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
        recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
        scores.append(0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall))
    return np.array(scores)


def score_row(name: str, labels: np.ndarray, probabilities: np.ndarray) -> dict[str, float | str]:
    predicted = probabilities.argmax(axis=1)
    per_class = per_class_f1(labels, predicted)
    row: dict[str, float | str] = {
        "model": name,
        "accuracy": float((predicted == labels).mean()),
        "macro_f1": float(per_class.mean()),
    }
    for label, value in zip(CLASSES, per_class):
        row[label] = float(value)
    return row


def product_rule(measurement: np.ndarray, network: np.ndarray) -> np.ndarray:
    combined = measurement * network
    total = combined.sum(axis=1, keepdims=True)
    total = np.where(total < 1e-12, 1.0, total)
    return combined / total


def print_score(title: str, row: dict[str, float | str]) -> None:
    print(
        f"  {title:12} acc {float(row['accuracy']):.3f}  "
        f"macro F1 {float(row['macro_f1']):.3f}",
        flush=True,
    )


def main() -> None:
    mlp_val = np.load(ZOO / "mlp_val.npy")
    mlp_test = np.load(ZOO / "mlp_test.npy")
    network_val = np.load(ZOO / "network_val.npy")
    network_test = np.load(ZOO / "network_test.npy")
    labels_val = np.load(ZOO / "labels_val.npy")
    labels_test = np.load(ZOO / "labels_test.npy")

    # 10 numbers per cell: MLP's 5 classes, then the network's 5 classes.
    X_val = np.hstack([mlp_val, network_val])
    X_test = np.hstack([mlp_test, network_test])
    print(f"stacker input: {X_val.shape[0]} val cells × {X_val.shape[1]} numbers", flush=True)

    stacker = LogisticRegression(max_iter=2000, random_state=SEED)
    stacker.fit(X_val, labels_val)
    stacked_val = stacker.predict_proba(X_val)
    stacked_test = stacker.predict_proba(X_test)

    product_val = product_rule(mlp_val, network_val)
    product_test = product_rule(mlp_test, network_test)

    print("\nvalidation (the stacker was trained here):", flush=True)
    for name, values in [
        ("mlp", mlp_val),
        ("network", network_val),
        ("product", product_val),
        ("stacker", stacked_val),
    ]:
        print_score(name, score_row(name, labels_val, values))

    print("\ntest (scored once):", flush=True)
    test_rows = []
    for name, values in [
        ("mlp", mlp_test),
        ("network", network_test),
        ("product", product_test),
        ("stacker", stacked_test),
    ]:
        row = score_row(name, labels_test, values)
        test_rows.append(row)
        print_score(name, row)

    disagree = mlp_test.argmax(1) != network_test.argmax(1)
    n_cells = int(disagree.sum())
    print(f"\ndisagreement subset on test: {n_cells} cells", flush=True)
    disagree_rows = []
    for name, values in [
        ("mlp", mlp_test),
        ("product", product_test),
        ("stacker", stacked_test),
    ]:
        n_correct = int((values[disagree].argmax(1) == labels_test[disagree]).sum())
        fraction = n_correct / n_cells if n_cells else 0.0
        disagree_rows.append((name, n_cells, n_correct, fraction))
        print(f"  {name:12} right on {n_correct}/{n_cells}", flush=True)

    fieldnames = ["model", "accuracy", "macro_f1", *CLASSES]
    with (OUT / "stacking.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(test_rows)
    with (OUT / "stacking_disagreement.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["model", "disagreement_cells", "correct", "fraction"])
        writer.writerows(disagree_rows)

    np.save(ZOO / "stacker_val.npy", stacked_val)
    np.save(ZOO / "stacker_test.npy", stacked_test)
    print("\nsaved reports/stacking.csv and reports/stacking_disagreement.csv", flush=True)


if __name__ == "__main__":
    main()

