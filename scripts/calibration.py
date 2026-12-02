"""Calibration of the network, the sigmoid gate, and the stacker.

Expected calibration error on the test split, in ten equal-width bins
of the top-class probability. A temperature for the network is chosen
only on the validation split, and only if that split shows the network
is overconfident (mean confidence above accuracy). Temperature scaling
does not change the predicted class.

The first training run did not save the gate weights. The gate is refit
here from zeros on the train split, with the frozen network and the
measurement logistic regression, which is the procedure in
scripts/train_models.py.

Run:
    conda activate practice_ai
    python scripts/calibration.py
"""

from __future__ import annotations

import csv
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from train_models import (  # noqa: E402
    SEED,
    SmallNet,
    apply_gate,
    fit_gate,
    fit_measurement_model,
    load_split,
    probabilities,
)

ROOT = SCRIPTS.parent
ZOO = ROOT / "reports" / "zoo"
OUT = ROOT / "reports"
FIGURES = ROOT / "docs" / "figures"
NETWORK_WEIGHTS = OUT / "small_network.pt"
CACHE = ROOT / "data" / "processed" / "measurements.npz"
N_BINS = 10


def expected_calibration_error(
    labels: np.ndarray, probs: np.ndarray, n_bins: int = N_BINS
) -> tuple[float, list[tuple[float, float, int]]]:
    confidence = probs.max(axis=1)
    correct = probs.argmax(axis=1) == labels
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = 0.0
    points: list[tuple[float, float, int]] = []
    for index in range(n_bins):
        lower, upper = edges[index], edges[index + 1]
        if index == n_bins - 1:
            mask = (confidence >= lower) & (confidence <= upper)
        else:
            mask = (confidence >= lower) & (confidence < upper)
        count = int(mask.sum())
        if count == 0:
            continue
        bin_confidence = float(confidence[mask].mean())
        bin_accuracy = float(correct[mask].mean())
        total += (count / len(labels)) * abs(bin_accuracy - bin_confidence)
        points.append((bin_confidence, bin_accuracy, count))
    return float(total), points


def negative_log_likelihood(labels: np.ndarray, probs: np.ndarray) -> float:
    chosen = probs[np.arange(len(labels)), labels]
    return float(-np.log(np.clip(chosen, 1e-12, None)).mean())


def scale_temperature(probs: np.ndarray, temperature: float) -> np.ndarray:
    logits = np.log(np.clip(probs, 1e-12, None))
    scaled = logits / temperature
    scaled -= scaled.max(axis=1, keepdims=True)
    exp = np.exp(scaled)
    return exp / exp.sum(axis=1, keepdims=True)


def choose_temperature(labels: np.ndarray, probs: np.ndarray) -> float:
    """Minimize validation NLL. Returns 1 when no warmer temperature helps."""
    best_temperature = 1.0
    best_loss = negative_log_likelihood(labels, probs)
    grid = np.concatenate([np.linspace(1.0, 3.0, 41), np.linspace(0.5, 1.0, 11)])
    for temperature in grid:
        loss = negative_log_likelihood(labels, scale_temperature(probs, float(temperature)))
        if loss < best_loss - 1e-6:
            best_loss = loss
            best_temperature = float(temperature)
    if best_temperature == 1.0:
        return 1.0
    refined = np.linspace(max(0.5, best_temperature - 0.1), best_temperature + 0.1, 21)
    for temperature in refined:
        loss = negative_log_likelihood(labels, scale_temperature(probs, float(temperature)))
        if loss < best_loss - 1e-6:
            best_loss = loss
            best_temperature = float(temperature)
    return best_temperature


def refit_gate() -> tuple[np.ndarray, np.ndarray]:
    """Gate probabilities on the validation and test cells, in zoo order."""
    blob = np.load(CACHE, allow_pickle=False)
    features = blob["features"]
    labels = blob["labels"]
    splits = blob["splits"]
    rows = load_split()
    split_names = np.array([split for _, _, split in rows])
    row_labels = np.array([label for _, label, _ in rows])
    if not np.array_equal(split_names, splits) or not np.array_equal(row_labels, labels):
        raise RuntimeError("measurements.npz is not in split.csv order")

    saved_val = np.load(ZOO / "labels_val.npy")
    saved_test = np.load(ZOO / "labels_test.npy")
    if not np.array_equal(labels[splits == "val"], saved_val):
        raise RuntimeError("validation labels do not match reports/zoo/labels_val.npy")
    if not np.array_equal(labels[splits == "test"], saved_test):
        raise RuntimeError("test labels do not match reports/zoo/labels_test.npy")

    print("fitting the measurement logistic regression", flush=True)
    measurement = fit_measurement_model(features[splits == "train"], labels[splits == "train"], features)

    print("running the frozen network on the training cells", flush=True)
    torch.manual_seed(SEED)
    model = SmallNet()
    state = torch.load(NETWORK_WEIGHTS, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    train_rows = [row for row in rows if row[2] == "train"]
    network = np.zeros_like(measurement)
    network[splits == "train"] = probabilities(model, train_rows)
    network[splits == "val"] = np.load(ZOO / "network_val.npy")
    network[splits == "test"] = np.load(ZOO / "network_test.npy")

    print("fitting the sigmoid gate on the training cells", flush=True)
    torch.manual_seed(SEED)
    weight, bias = fit_gate(
        features[splits == "train"],
        labels[splits == "train"],
        measurement[splits == "train"],
        network[splits == "train"],
    )
    gated, mix = apply_gate(features, measurement, network, weight, bias, features[splits == "train"])
    gate_val = gated[splits == "val"]
    gate_test = gated[splits == "test"]
    np.save(ZOO / "gate_val.npy", gate_val)
    np.save(ZOO / "gate_test.npy", gate_test)

    test_labels = labels[splits == "test"]
    test_accuracy = float((gate_test.argmax(1) == test_labels).mean())
    disagree = measurement[splits == "test"].argmax(1) != network[splits == "test"].argmax(1)
    gate_correct = int((gate_test[disagree].argmax(1) == test_labels[disagree]).sum())
    print(
        f"refit gate: test acc {test_accuracy:.3f}, "
        f"disagreement cells {int(disagree.sum())}, gate right on {gate_correct}, "
        f"weight mean {float(mix[splits == 'test'].mean()):.3f}",
        flush=True,
    )
    return gate_val, gate_test


def write_table(path: Path, rows: list[dict[str, float | str]]) -> None:
    fieldnames = ["model", "split", "ece", "accuracy", "mean_confidence", "temperature"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plot_reliability(
    curves: list[tuple[str, list[tuple[float, float, int]]]],
    path: Path,
) -> None:
    figure, axis = plt.subplots(figsize=(6.2, 5.2))
    axis.plot([0, 1], [0, 1], color="0.55", linestyle="--", linewidth=1, label="perfect")
    for name, points in curves:
        if not points:
            continue
        xs = [point[0] for point in points]
        ys = [point[1] for point in points]
        axis.plot(xs, ys, marker="o", linewidth=1.6, label=name)
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.set_xlabel("Mean confidence in the bin")
    axis.set_ylabel("Accuracy in the bin")
    axis.set_title("Reliability on the test split")
    axis.set_aspect("equal", adjustable="box")
    axis.legend(frameon=False, loc="upper left")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main() -> None:
    labels_val = np.load(ZOO / "labels_val.npy")
    labels_test = np.load(ZOO / "labels_test.npy")
    network_val = np.load(ZOO / "network_val.npy")
    network_test = np.load(ZOO / "network_test.npy")
    stacker_test = np.load(ZOO / "stacker_test.npy")
    gate_val, gate_test = refit_gate()

    val_confidence = float(network_val.max(axis=1).mean())
    val_accuracy = float((network_val.argmax(1) == labels_val).mean())
    overconfident = val_confidence > val_accuracy
    print(
        f"network validation: accuracy {val_accuracy:.3f}, "
        f"mean confidence {val_confidence:.3f}",
        flush=True,
    )

    temperature = 1.0
    network_test_scaled = network_test
    if overconfident:
        temperature = choose_temperature(labels_val, network_val)
        print(f"validation temperature {temperature:.2f}", flush=True)
        if temperature > 1.0:
            network_test_scaled = scale_temperature(network_test, temperature)
            same_class = np.array_equal(network_test.argmax(1), network_test_scaled.argmax(1))
            if not same_class:
                raise RuntimeError("temperature scaling changed a predicted class")
            np.save(ZOO / "network_test_scaled.npy", network_test_scaled)
        else:
            print("no temperature above 1 lowered the validation loss", flush=True)
            temperature = 1.0
    else:
        print("network is not overconfident on validation; temperature left at 1", flush=True)

    models: list[tuple[str, str, np.ndarray, np.ndarray, float]] = [
        ("network", "validation", labels_val, network_val, 1.0),
        ("network", "test", labels_test, network_test, 1.0),
        ("gate", "test", labels_test, gate_test, 1.0),
        ("stacker", "test", labels_test, stacker_test, 1.0),
    ]
    if temperature > 1.0:
        models.append(("network-scaled", "test", labels_test, network_test_scaled, temperature))

    rows = []
    curves = []
    print("\ncalibration:", flush=True)
    for name, split, labels, probs, used_temperature in models:
        ece, points = expected_calibration_error(labels, probs)
        accuracy = float((probs.argmax(1) == labels).mean())
        confidence = float(probs.max(axis=1).mean())
        rows.append(
            {
                "model": name,
                "split": split,
                "ece": ece,
                "accuracy": accuracy,
                "mean_confidence": confidence,
                "temperature": used_temperature,
            }
        )
        print(
            f"  {name:16} {split:10} ECE {ece:.3f}  "
            f"acc {accuracy:.3f}  confidence {confidence:.3f}",
            flush=True,
        )
        if split == "test":
            label = name
            if name == "network-scaled":
                label = f"network, T={temperature:.2f}"
            curves.append((f"{label}  ECE {ece:.3f}", points))

    # The gate's validation ECE is a check that the refit is scored on
    # cells it did not train on. It is not used to choose anything.
    gate_val_ece, _ = expected_calibration_error(labels_val, gate_val)
    print(f"  {'gate':16} {'validation':10} ECE {gate_val_ece:.3f}", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    write_table(OUT / "calibration.csv", rows)
    plot_reliability(curves, OUT / "reliability.png")
    shutil.copyfile(OUT / "reliability.png", FIGURES / "reliability.png")
    print("saved reports/calibration.csv and reports/reliability.png", flush=True)


if __name__ == "__main__":
    main()
