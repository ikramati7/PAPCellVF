"""Day 3 of the fusion study: four fixed fusion rules.

Combines the best measurement model (MLP) with the frozen small image
network. Every rule's extra knob, if it has one, is chosen on the
validation split. The test split is scored once after that choice.

Rules
-----
average          0.5 * MLP + 0.5 * network
weighted-average w * network + (1-w) * MLP, w chosen on validation F1
product          row-normalised elementwise product of the two probability vectors
max-confidence   for each cell, keep the model whose top probability is higher

Run inside practice_ai:
    conda activate practice_ai
    python scripts/fusion_rules.py
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
SPLIT = ROOT / "data" / "processed" / "split.csv"
ZOO = ROOT / "reports" / "zoo"
NETWORK_WEIGHTS = ROOT / "reports" / "small_network.pt"
OUT = ROOT / "reports"
CLASSES = [
    "Superficial-Intermediate",
    "Parabasal",
    "Koilocytotic",
    "Dyskeratotic",
    "Metaplastic",
]
CLASS_TO_INDEX = {name: i for i, name in enumerate(CLASSES)}
IMAGE_SIZE = 64
BATCH = 64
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


class CellSet(Dataset):
    def __init__(self, rows: list[tuple[Path, int, str]]):
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        path, label, _ = self.rows[index]
        image = Image.open(path).convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE))
        array = np.asarray(image, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(array.transpose(2, 0, 1))
        return tensor, label


class SmallNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Linear(64 * 8 * 8, len(CLASSES))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        hidden = self.features(inputs)
        return self.classifier(hidden.flatten(1))


def network_probabilities(rows: list[tuple[Path, int, str]]) -> np.ndarray:
    torch.manual_seed(SEED)
    model = SmallNet()
    state = torch.load(NETWORK_WEIGHTS, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    loader = DataLoader(CellSet(rows), batch_size=BATCH)
    output = []
    with torch.no_grad():
        for inputs, _ in loader:
            output.append(torch.softmax(model(inputs), dim=1).numpy())
    return np.concatenate(output)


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


def accuracy(labels: np.ndarray, predicted: np.ndarray) -> float:
    return float((predicted == labels).mean())


def score_row(name: str, labels: np.ndarray, probabilities: np.ndarray) -> dict[str, float | str]:
    predicted = probabilities.argmax(axis=1)
    per_class = per_class_f1(labels, predicted)
    row: dict[str, float | str] = {
        "model": name,
        "accuracy": accuracy(labels, predicted),
        "macro_f1": float(per_class.mean()),
    }
    for label, value in zip(CLASSES, per_class):
        row[label] = float(value)
    return row


def normalise_rows(values: np.ndarray) -> np.ndarray:
    total = values.sum(axis=1, keepdims=True)
    total = np.where(total < 1e-12, 1.0, total)
    return values / total


def product_rule(measurement: np.ndarray, network: np.ndarray) -> np.ndarray:
    return normalise_rows(measurement * network)


def max_confidence(measurement: np.ndarray, network: np.ndarray) -> np.ndarray:
    use_network = network.max(axis=1) >= measurement.max(axis=1)
    combined = measurement.copy()
    combined[use_network] = network[use_network]
    return combined


def weighted_average(measurement: np.ndarray, network: np.ndarray, weight: float) -> np.ndarray:
    return weight * network + (1.0 - weight) * measurement


def choose_weight(measurement: np.ndarray, network: np.ndarray, labels: np.ndarray) -> float:
    best_weight = 0.5
    best_f1 = -1.0
    for step in range(11):
        weight = step / 10.0
        fused = weighted_average(measurement, network, weight)
        score = macro_f1(labels, fused.argmax(1))
        print(f"  weight {weight:.1f}  val macro F1 {score:.3f}", flush=True)
        if score > best_f1:
            best_f1 = score
            best_weight = weight
    return best_weight


def disagreement_counts(
    measurement: np.ndarray, network: np.ndarray, fused: np.ndarray, labels: np.ndarray
) -> tuple[int, int]:
    disagree = measurement.argmax(1) != network.argmax(1)
    correct = int((fused[disagree].argmax(1) == labels[disagree]).sum())
    return int(disagree.sum()), correct


def main() -> None:
    rows = load_split()
    val_rows = [row for row in rows if row[2] == "val"]
    test_rows = [row for row in rows if row[2] == "test"]
    labels_val = np.load(ZOO / "labels_val.npy")
    labels_test = np.load(ZOO / "labels_test.npy")
    mlp_val = np.load(ZOO / "mlp_val.npy")
    mlp_test = np.load(ZOO / "mlp_test.npy")

    print("running the frozen image network on val and test", flush=True)
    network_val = network_probabilities(val_rows)
    network_test = network_probabilities(test_rows)
    np.save(ZOO / "network_val.npy", network_val)
    np.save(ZOO / "network_test.npy", network_test)

    print("\nchoosing the weighted-average mix on validation:", flush=True)
    chosen_weight = choose_weight(mlp_val, network_val, labels_val)
    print(f"chosen weight (share given to the network): {chosen_weight:.1f}", flush=True)

    val_fused = {
        "mlp": mlp_val,
        "network": network_val,
        "average": weighted_average(mlp_val, network_val, 0.5),
        "weighted-average": weighted_average(mlp_val, network_val, chosen_weight),
        "product": product_rule(mlp_val, network_val),
        "max-confidence": max_confidence(mlp_val, network_val),
    }
    test_fused = {
        "mlp": mlp_test,
        "network": network_test,
        "average": weighted_average(mlp_test, network_test, 0.5),
        "weighted-average": weighted_average(mlp_test, network_test, chosen_weight),
        "product": product_rule(mlp_test, network_test),
        "max-confidence": max_confidence(mlp_test, network_test),
    }

    print("\nvalidation (used to choose the mix):", flush=True)
    val_rows_out = []
    for name, values in val_fused.items():
        row = score_row(name, labels_val, values)
        val_rows_out.append(row)
        print(f"  {name:18} acc {row['accuracy']:.3f}  macro F1 {row['macro_f1']:.3f}", flush=True)

    print("\ntest (scored once):", flush=True)
    test_rows_out = []
    for name, values in test_fused.items():
        row = score_row(name, labels_test, values)
        test_rows_out.append(row)
        print(f"  {name:18} acc {row['accuracy']:.3f}  macro F1 {row['macro_f1']:.3f}", flush=True)

    print("\ndisagreement subset on test (MLP vs network):", flush=True)
    disagree_rows = []
    for name in ["average", "weighted-average", "product", "max-confidence"]:
        n_cells, n_correct = disagreement_counts(
            mlp_test, network_test, test_fused[name], labels_test
        )
        disagree_rows.append((name, n_cells, n_correct, n_correct / n_cells if n_cells else 0.0))
        print(f"  {name:18} right on {n_correct}/{n_cells}", flush=True)

    fieldnames = ["model", "accuracy", "macro_f1", *CLASSES]
    with (OUT / "fusion_rules_validation.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(val_rows_out)
    with (OUT / "fusion_rules.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(test_rows_out)
    with (OUT / "fusion_disagreement.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["rule", "disagreement_cells", "correct", "fraction", "network_weight"])
        for name, n_cells, n_correct, fraction in disagree_rows:
            writer.writerow([name, n_cells, n_correct, fraction, chosen_weight])

    best_val = max(val_rows_out, key=lambda row: float(row["macro_f1"]))
    print(
        f"\nbest on validation: {best_val['model']} "
        f"(macro F1 {float(best_val['macro_f1']):.3f})",
        flush=True,
    )
    print("saved reports/fusion_rules.csv and reports/fusion_disagreement.csv", flush=True)


if __name__ == "__main__":
    main()
