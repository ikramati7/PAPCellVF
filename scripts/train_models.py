"""Train the four SIPaKMeD models from scratch and score the frozen test split once.

No pretrained network is loaded. Run again to retrain from the same split.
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
SEED = 42
MAX_EPOCHS = 13
PATIENCE = 3
BATCH = 64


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


def collect_features(rows: list[tuple[Path, int, str]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    collected = []
    for index, (path, _, _) in enumerate(rows, start=1):
        collected.append(measurement_features(path))
        if index % 500 == 0 or index == len(rows):
            print(f"measurements {index}/{len(rows)}", flush=True)
    features = np.stack(collected)
    labels = np.array([label for _, label, _ in rows], dtype=np.int64)
    splits = np.array([split for _, _, split in rows])
    return features, labels, splits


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


def train_network(train_rows, val_rows) -> SmallNet:
    torch.manual_seed(SEED)
    model = SmallNet()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    train_loader = DataLoader(CellSet(train_rows), batch_size=BATCH, shuffle=True)
    val_loader = DataLoader(CellSet(val_rows), batch_size=BATCH)
    best_state = None
    best_loss = float("inf")
    waits = 0
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        for inputs, labels in train_loader:
            optimizer.zero_grad()
            loss = loss_fn(model(inputs), labels)
            loss.backward()
            optimizer.step()
        model.eval()
        total = 0.0
        count = 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                total += loss_fn(model(inputs), labels).item() * len(labels)
                count += len(labels)
        val_loss = total / count
        print(f"network epoch {epoch}: validation loss {val_loss:.4f}", flush=True)
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
            waits = 0
        else:
            waits += 1
            if waits >= PATIENCE:
                break
    model.load_state_dict(best_state)
    return model


def probabilities(model: SmallNet, rows) -> np.ndarray:
    loader = DataLoader(CellSet(rows), batch_size=BATCH)
    output = []
    model.eval()
    with torch.no_grad():
        for inputs, _ in loader:
            output.append(torch.softmax(model(inputs), dim=1).numpy())
    return np.concatenate(output)


def fit_gate(features: np.ndarray, labels: np.ndarray, measurement, network) -> tuple[np.ndarray, float]:
    scaler_mean = features.mean(axis=0)
    scaler_std = features.std(axis=0) + 1e-6
    scaled = (features - scaler_mean) / scaler_std
    weight = torch.zeros(scaled.shape[1], requires_grad=True)
    bias = torch.zeros(1, requires_grad=True)
    measurement_t = torch.tensor(measurement, dtype=torch.float32)
    network_t = torch.tensor(network, dtype=torch.float32)
    labels_t = torch.tensor(labels, dtype=torch.int64)
    scaled_t = torch.tensor(scaled, dtype=torch.float32)
    optimizer = torch.optim.Adam([weight, bias], lr=1e-2)
    for _ in range(200):
        optimizer.zero_grad()
        mix = torch.sigmoid(scaled_t @ weight + bias)
        combined = mix[:, None] * network_t + (1.0 - mix[:, None]) * measurement_t
        loss = nn.functional.nll_loss(torch.log(combined.clamp(min=1e-8)), labels_t)
        loss.backward()
        optimizer.step()
    return weight.detach().numpy(), float(bias.detach())


def apply_gate(features, measurement, network, weight, bias, train_features) -> tuple[np.ndarray, np.ndarray]:
    mean = train_features.mean(axis=0)
    std = train_features.std(axis=0) + 1e-6
    scaled = (features - mean) / std
    mix = 1.0 / (1.0 + np.exp(-(scaled @ weight + bias)))
    combined = mix[:, None] * network + (1.0 - mix[:, None]) * measurement
    return combined, mix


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


def confusion_matrix(labels: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    matrix = np.zeros((len(CLASSES), len(CLASSES)), dtype=np.int64)
    for truth, guess in zip(labels, predicted):
        matrix[int(truth), int(guess)] += 1
    return matrix


def fit_measurement_model(train_features: np.ndarray, train_labels: np.ndarray, features: np.ndarray) -> np.ndarray:
    """Multinomial logistic regression, L2 penalty, fit on the train split only."""
    mean = train_features.mean(axis=0)
    std = train_features.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)

    def scale(values: np.ndarray) -> np.ndarray:
        return (values - mean) / std

    torch.manual_seed(SEED)
    layer = nn.Linear(train_features.shape[1], len(CLASSES))
    optimizer = torch.optim.LBFGS(layer.parameters(), lr=1.0, max_iter=80, line_search_fn="strong_wolfe")
    inputs = torch.tensor(scale(train_features), dtype=torch.float32)
    targets = torch.tensor(train_labels, dtype=torch.int64)

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        loss = nn.functional.cross_entropy(layer(inputs), targets)
        loss = loss + 0.5 * layer.weight.pow(2).sum() / len(targets)
        loss.backward()
        return loss

    optimizer.step(closure)
    with torch.no_grad():
        logits = layer(torch.tensor(scale(features), dtype=torch.float32))
        return torch.softmax(logits, dim=1).numpy()


def score(name: str, labels: np.ndarray, probabilities_array: np.ndarray) -> dict[str, float | str]:
    predicted = probabilities_array.argmax(axis=1)
    per_class = per_class_f1(labels, predicted)
    row: dict[str, float | str] = {
        "model": name,
        "accuracy": float((predicted == labels).mean()),
        "macro_f1": float(per_class.mean()),
    }
    for label, value in zip(CLASSES, per_class):
        row[label] = float(value)
    return row


def main() -> None:
    np.random.seed(SEED)
    rows = load_split()
    print(f"reading measurements for {len(rows)} cells", flush=True)
    features, labels, splits = collect_features(rows)
    train = splits == "train"
    val = splits == "val"
    test = splits == "test"
    print("fitting measurement model", flush=True)
    measurement = fit_measurement_model(features[train], labels[train], features)

    by_split = {
        "train": [row for row, split in zip(rows, splits) if split == "train"],
        "val": [row for row, split in zip(rows, splits) if split == "val"],
        "test": [row for row, split in zip(rows, splits) if split == "test"],
    }
    network = train_network(by_split["train"], by_split["val"])
    network_probabilities = np.zeros_like(measurement)
    for split_name, split_rows in by_split.items():
        mask = splits == split_name
        network_probabilities[mask] = probabilities(network, split_rows)

    average = 0.5 * measurement + 0.5 * network_probabilities
    gate_weight, gate_bias = fit_gate(
        features[train], labels[train], measurement[train], network_probabilities[train]
    )
    gated, mix = apply_gate(
        features, measurement, network_probabilities, gate_weight, gate_bias, features[train]
    )

    names = {
        "measurements": measurement,
        "network": network_probabilities,
        "average": average,
        "gate": gated,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    scores = [score(name, labels[test], values[test]) for name, values in names.items()]
    with (OUT / "test_scores.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(scores[0]))
        writer.writeheader()
        writer.writerows(scores)

    disagree = measurement[test].argmax(1) != network_probabilities[test].argmax(1)
    test_labels = labels[test]
    summary = {
        "disagreement_cells": int(disagree.sum()),
        "average_correct": int((average[test][disagree].argmax(1) == test_labels[disagree]).sum()),
        "gate_correct": int((gated[test][disagree].argmax(1) == test_labels[disagree]).sum()),
        "gate_weight_mean": float(mix[test].mean()),
        "gate_weight_min": float(mix[test].min()),
        "gate_weight_max": float(mix[test].max()),
    }
    with (OUT / "disagreement.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(summary.keys())
        writer.writerow(summary.values())
    matrix = confusion_matrix(test_labels, gated[test].argmax(1))
    np.savetxt(OUT / "gate_confusion.csv", matrix, fmt="%d", delimiter=",")
    torch.save(network.state_dict(), OUT / "small_network.pt")
    for row in scores:
        print(f"{row['model']}: accuracy {row['accuracy']:.3f}, macro F1 {row['macro_f1']:.3f}")
    print(
        "disagreement cells "
        f"{summary['disagreement_cells']}: average correct {summary['average_correct']}, "
        f"gate correct {summary['gate_correct']}"
    )


if __name__ == "__main__":
    main()
