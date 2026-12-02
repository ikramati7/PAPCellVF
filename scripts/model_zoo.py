"""Day 2 of the fusion study: measurement-model zoo.

Trains six classical families on the same measurement table used by
scripts/train_models.py, chooses each family's small hyperparameter on
validation macro F1, scores the test split once for the chosen configs,
and saves validation/test probabilities under reports/zoo/ so the fusion
comparisons (day 3 and 4) never retrain the zoo.

Standalone: no torch needed. Run: python3 scripts/model_zoo.py
"""

from __future__ import annotations

import csv
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
SPLIT = ROOT / "data" / "processed" / "split.csv"
CACHE = ROOT / "data" / "processed" / "measurements.npz"
OUT = ROOT / "reports" / "zoo"
CLASSES = [
    "Superficial-Intermediate",
    "Parabasal",
    "Koilocytotic",
    "Dyskeratotic",
    "Metaplastic",
]
CLASS_TO_INDEX = {name: i for i, name in enumerate(CLASSES)}
SEED = 42


def load_split() -> list[tuple[Path, int, str]]:
    rows = []
    with SPLIT.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            rows.append(
                (
                    RAW / row["filename"],
                    CLASS_TO_INDEX[row["class_name"]],
                    row["split"],
                )
            )
    return rows


def measurement_features(path: Path) -> np.ndarray:
    """Same 12 measurements as train_models.py."""
    image = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)
    height, width, _ = image.shape
    mean = image.mean(axis=(0, 1))
    std = image.std(axis=(0, 1))
    y0, y1 = height // 3, 2 * height // 3
    x0, x1 = width // 3, 2 * width // 3
    center = image[y0:y1, x0:x1].mean()
    border = (image.mean() * height * width - image[y0:y1, x0:x1].mean() * (y1 - y0) * (x1 - x0)) / (
        height * width - (y1 - y0) * (x1 - x0)
    )
    red, green, blue = image[:, :, 0], image[:, :, 1], image[:, :, 2]
    orange = np.mean((red > green) & (red > blue) & (red > 140))
    return np.array(
        [
            mean[0],
            mean[1],
            mean[2],
            std[0],
            std[1],
            std[2],
            center,
            border,
            orange,
            width,
            height,
            width / height,
        ],
        dtype=np.float32,
    )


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


def macro_f1(labels: np.ndarray, predicted: np.ndarray) -> float:
    return float(per_class_f1(labels, predicted).mean())


def get_features() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if CACHE.exists():
        blob = np.load(CACHE, allow_pickle=False)
        print("loaded cached measurements", flush=True)
        return blob["features"], blob["labels"], blob["splits"]
    rows = load_split()
    collected = []
    for index, (path, _, _) in enumerate(rows, start=1):
        collected.append(measurement_features(path))
        if index % 500 == 0 or index == len(rows):
            print(f"measurements {index}/{len(rows)}", flush=True)
    features = np.stack(collected)
    labels = np.array([label for _, label, _ in rows], dtype=np.int64)
    splits = np.array([split for _, _, split in rows])
    np.savez(CACHE, features=features, labels=labels, splits=splits)
    return features, labels, splits


def zoo_configs() -> list[tuple[str, str, object]]:
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.svm import SVC

    return [
        ("logreg", "C=0.1", LogisticRegression(C=0.1, max_iter=3000)),
        ("logreg", "C=10", LogisticRegression(C=10.0, max_iter=3000)),
        ("svm", "C=1", SVC(C=1.0, probability=True, random_state=SEED)),
        ("svm", "C=10", SVC(C=10.0, probability=True, random_state=SEED)),
        ("random-forest", "depth=12", RandomForestClassifier(n_estimators=300, max_depth=12, n_jobs=-1, random_state=SEED)),
        ("random-forest", "full", RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=SEED)),
        ("boosting", "hist", HistGradientBoostingClassifier(random_state=SEED)),
        ("knn", "k=5", KNeighborsClassifier(5, n_jobs=-1)),
        ("knn", "k=15", KNeighborsClassifier(15, n_jobs=-1)),
        ("mlp", "hidden=64", MLPClassifier((64,), max_iter=600, random_state=SEED)),
    ]


def main() -> None:
    features, labels, splits = get_features()
    train = splits == "train"
    val = splits == "val"
    test = splits == "test"
    print(f"cells: train {int(train.sum())}, val {int(val.sum())}, test {int(test.sum())}", flush=True)

    mean = features[train].mean(axis=0)
    std = features[train].std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    scaled = (features - mean) / std

    OUT.mkdir(parents=True, exist_ok=True)
    table = []
    best: dict[str, dict] = {}
    for family, config, model in zoo_configs():
        start = time.time()
        model.fit(scaled[train], labels[train])
        val_prob = model.predict_proba(scaled[val])
        val_f1 = macro_f1(labels[val], val_prob.argmax(1))
        val_acc = float((val_prob.argmax(1) == labels[val]).mean())
        elapsed = time.time() - start
        print(
            f"{family:14} {config:9} val acc {val_acc:.3f}  val macro F1 {val_f1:.3f}  ({elapsed:.0f}s)",
            flush=True,
        )
        table.append(
            {
                "family": family,
                "config": config,
                "val_accuracy": val_acc,
                "val_macro_f1": val_f1,
            }
        )
        if family not in best or val_f1 > best[family]["val_f1"]:
            best[family] = {"val_f1": val_f1, "config": config, "model": model}

    with (OUT / "zoo_validation.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["family", "config", "val_accuracy", "val_macro_f1"])
        writer.writeheader()
        writer.writerows(table)

    print("\nfamily-best models, scored once on the test split:", flush=True)
    summary = []
    for family in sorted(best):
        entry = best[family]
        model = entry["model"]
        val_prob = model.predict_proba(scaled[val])
        test_prob = model.predict_proba(scaled[test])
        np.save(OUT / f"{family}_val.npy", val_prob)
        np.save(OUT / f"{family}_test.npy", test_prob)
        test_f1 = macro_f1(labels[test], test_prob.argmax(1))
        test_acc = float((test_prob.argmax(1) == labels[test]).mean())
        summary.append((family, entry["config"], entry["val_f1"], test_acc, test_f1))
        print(
            f"{family:14} {entry['config']:9} val F1 {entry['val_f1']:.3f} | "
            f"test acc {test_acc:.3f}  test macro F1 {test_f1:.3f}",
            flush=True,
        )

    with (OUT / "zoo_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["family", "config", "val_macro_f1", "test_accuracy", "test_macro_f1"])
        writer.writerows(summary)
    np.save(OUT / "labels_val.npy", labels[val])
    np.save(OUT / "labels_test.npy", labels[test])
    print("\nsaved probabilities to reports/zoo/", flush=True)


if __name__ == "__main__":
    main()
