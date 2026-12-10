"""Repeat the fusion protocol on the frozen Herlev split.

Same measurement numbers, same small network, same fixed rules, and the
same stacking logistic regression as the SIPaKMeD study. Choices are made
on the validation split. The test split is scored once.

The review curve uses the fixed rule with the best validation macro F1.
The 10% and 20% review budgets are fixed in advance.

Run:
    conda activate practice_ai
    python scripts/prepare_herlev.py
    python scripts/herlev_study.py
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
from PIL import Image
from sklearn.linear_model import LogisticRegression
from torch import nn
from torch.utils.data import DataLoader, Dataset

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from model_zoo import measurement_features, zoo_configs  # noqa: E402

ROOT = SCRIPTS.parent
RAW = ROOT / "data" / "raw"
SPLIT = ROOT / "data" / "processed" / "herlev_split.csv"
OUT = ROOT / "reports" / "herlev"
FIGURES = ROOT / "docs" / "figures"
CACHE = ROOT / "data" / "processed" / "herlev_measurements.npz"
CLASSES = [
    "normal_superficial",
    "normal_intermediate",
    "normal_columnar",
    "light_dysplastic",
    "moderate_dysplastic",
    "severe_dysplastic",
    "carcinoma_in_situ",
]
CLASS_TO_INDEX = {name: index for index, name in enumerate(CLASSES)}
IMAGE_SIZE = 64
SEED = 42
MAX_EPOCHS = 13
PATIENCE = 3
BATCH = 64
BUDGETS = (0.10, 0.20)
MIN_KEPT = 0.50


def load_split() -> list[tuple[Path, int, str]]:
    rows = []
    with SPLIT.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            rows.append((RAW / row["filename"], CLASS_TO_INDEX[row["class_name"]], row["split"]))
    return rows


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


def get_features(rows: list[tuple[Path, int, str]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if CACHE.exists():
        blob = np.load(CACHE, allow_pickle=False)
        print("loaded cached Herlev measurements", flush=True)
        return blob["features"], blob["labels"], blob["splits"]
    collected = []
    for index, (path, _, _) in enumerate(rows, start=1):
        collected.append(measurement_features(path))
        if index % 200 == 0 or index == len(rows):
            print(f"measurements {index}/{len(rows)}", flush=True)
    features = np.stack(collected)
    labels = np.array([label for _, label, _ in rows], dtype=np.int64)
    splits = np.array([split for _, _, split in rows])
    np.savez(CACHE, features=features, labels=labels, splits=splits)
    return features, labels, splits


def run_zoo(
    features: np.ndarray, labels: np.ndarray, splits: np.ndarray
) -> tuple[str, np.ndarray, np.ndarray]:
    train = splits == "train"
    val = splits == "val"
    test = splits == "test"
    mean = features[train].mean(axis=0)
    std = features[train].std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    scaled = (features - mean) / std
    table = []
    best: dict[str, dict] = {}
    for family, config, model in zoo_configs():
        model.fit(scaled[train], labels[train])
        val_prob = model.predict_proba(scaled[val])
        val_f1 = macro_f1(labels[val], val_prob.argmax(1))
        print(f"  {family:14} {config:9} val macro F1 {val_f1:.3f}", flush=True)
        table.append({"family": family, "config": config, "val_accuracy": float((val_prob.argmax(1) == labels[val]).mean()), "val_macro_f1": val_f1})
        if family not in best or val_f1 > best[family]["val_f1"]:
            best[family] = {"val_f1": val_f1, "config": config, "model": model}
    with (OUT / "zoo_validation.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["family", "config", "val_accuracy", "val_macro_f1"])
        writer.writeheader()
        writer.writerows(table)
    summary = []
    winner_name = ""
    winner_f1 = -1.0
    winner_val = None
    winner_test = None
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
            f"  {family:14} {entry['config']:9} val F1 {entry['val_f1']:.3f} | "
            f"test acc {test_acc:.3f}  test macro F1 {test_f1:.3f}",
            flush=True,
        )
        if entry["val_f1"] > winner_f1:
            winner_f1 = entry["val_f1"]
            winner_name = family
            winner_val = val_prob
            winner_test = test_prob
    with (OUT / "zoo_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["family", "config", "val_macro_f1", "test_accuracy", "test_macro_f1"])
        writer.writerows(summary)
    print(f"best measurement model on validation: {winner_name}", flush=True)
    return winner_name, winner_val, winner_test


class CellSet(Dataset):
    def __init__(self, rows: list[tuple[Path, int, str]]):
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        path, label, _ = self.rows[index]
        image = Image.open(path).convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE))
        array = np.asarray(image, dtype=np.float32) / 255.0
        return torch.from_numpy(array.transpose(2, 0, 1)), label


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


def train_network(train_rows, val_rows) -> tuple[SmallNet, int]:
    torch.manual_seed(SEED)
    model = SmallNet()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    train_loader = DataLoader(CellSet(train_rows), batch_size=BATCH, shuffle=True)
    val_loader = DataLoader(CellSet(val_rows), batch_size=BATCH)
    best_state = None
    best_loss = float("inf")
    best_epoch = 1
    waits = 0
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        for inputs, targets in train_loader:
            optimizer.zero_grad()
            loss = loss_fn(model(inputs), targets)
            loss.backward()
            optimizer.step()
        model.eval()
        total = 0.0
        count = 0
        with torch.no_grad():
            for inputs, targets in val_loader:
                total += loss_fn(model(inputs), targets).item() * len(targets)
                count += len(targets)
        val_loss = total / count
        print(f"  network epoch {epoch}: validation loss {val_loss:.4f}", flush=True)
        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
            waits = 0
        else:
            waits += 1
            if waits >= PATIENCE:
                break
    model.load_state_dict(best_state)
    return model, best_epoch


def probabilities(model: SmallNet, rows) -> np.ndarray:
    loader = DataLoader(CellSet(rows), batch_size=BATCH)
    output = []
    model.eval()
    with torch.no_grad():
        for inputs, _ in loader:
            output.append(torch.softmax(model(inputs), dim=1).numpy())
    return np.concatenate(output)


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
        score = macro_f1(labels, weighted_average(measurement, network, weight).argmax(1))
        print(f"  weight {weight:.1f}  val macro F1 {score:.3f}", flush=True)
        if score > best_f1:
            best_f1 = score
            best_weight = weight
    return best_weight


def write_scores(path: Path, rows: list[dict[str, float | str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["model", "accuracy", "macro_f1", *CLASSES])
        writer.writeheader()
        writer.writerows(rows)


def review_curve(labels: np.ndarray, probabilities: np.ndarray) -> tuple[list[tuple[int, float]], list[tuple]]:
    confidence = probabilities.max(axis=1)
    predicted = probabilities.argmax(axis=1)
    order = np.argsort(confidence, kind="mergesort")
    n_cells = len(labels)
    points = []
    for n_kept in range(int(np.ceil(MIN_KEPT * n_cells)), n_cells + 1):
        kept = order[-n_kept:]
        points.append((n_kept, float((predicted[kept] == labels[kept]).mean())))
    class_rows = []
    for budget in BUDGETS:
        n_review = int(round(budget * n_cells))
        reviewed = labels[order[:n_review]]
        for class_index, name in enumerate(CLASSES):
            in_review = int((reviewed == class_index).sum())
            in_test = int((labels == class_index).sum())
            class_rows.append(
                (
                    budget,
                    name,
                    in_review,
                    in_test,
                    in_review / n_review if n_review else 0.0,
                    in_review / in_test if in_test else 0.0,
                )
            )
    return points, class_rows


def plot_review(points: list[tuple[int, float]], n_cells: int, rule: str, path: Path) -> None:
    fractions = [n_kept / n_cells for n_kept, _ in points]
    accuracies = [accuracy for _, accuracy in points]
    figure, axis = plt.subplots(figsize=(6.4, 4.6))
    axis.plot(fractions, accuracies, color="#1f4e79", linewidth=1.8, label=rule)
    for budget in BUDGETS:
        n_kept = n_cells - int(round(budget * n_cells))
        match = [accuracy for kept, accuracy in points if kept == n_kept]
        if match:
            axis.scatter(
                [n_kept / n_cells],
                match,
                color="#1f4e79",
                zorder=3,
                label=f"{int(budget * 100)}% reviewed ({match[0]:.3f})",
            )
    axis.axhline(
        accuracies[-1],
        color="0.55",
        linestyle="--",
        linewidth=1,
        label=f"all cells kept ({accuracies[-1]:.3f})",
    )
    axis.set_xlim(MIN_KEPT, 1.0)
    axis.set_ylim(min(accuracies) - 0.02, min(1.0, max(accuracies) + 0.02))
    axis.set_xlabel("Fraction of test cells kept")
    axis.set_ylabel("Accuracy on kept cells")
    axis.set_title(f"Herlev review option, {rule}")
    axis.legend(frameon=False, loc="upper right")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main() -> None:
    if not SPLIT.exists():
        raise SystemExit("Missing data/processed/herlev_split.csv. Run scripts/prepare_herlev.py first.")
    rows = load_split()
    labels_all = np.array([label for _, label, _ in rows], dtype=np.int64)
    splits = np.array([split for _, _, split in rows])
    print(f"cells: {len(rows)}", flush=True)
    features, cached_labels, cached_splits = get_features(rows)
    if not np.array_equal(cached_labels, labels_all) or not np.array_equal(cached_splits, splits):
        raise RuntimeError("herlev_measurements.npz does not match herlev_split.csv")

    OUT.mkdir(parents=True, exist_ok=True)
    print("\nmeasurement zoo", flush=True)
    winner, measure_val, measure_test = run_zoo(features, labels_all, splits)
    np.save(OUT / "labels_val.npy", labels_all[splits == "val"])
    np.save(OUT / "labels_test.npy", labels_all[splits == "test"])

    by_split = {name: [row for row in rows if row[2] == name] for name in ("train", "val", "test")}
    print("\ntraining the small network", flush=True)
    network, chosen_epoch = train_network(by_split["train"], by_split["val"])
    torch.save(network.state_dict(), OUT / "small_network.pt")
    print(f"chosen epoch {chosen_epoch}", flush=True)
    network_val = probabilities(network, by_split["val"])
    network_test = probabilities(network, by_split["test"])
    np.save(OUT / "network_val.npy", network_val)
    np.save(OUT / "network_test.npy", network_test)
    labels_val = labels_all[splits == "val"]
    labels_test = labels_all[splits == "test"]

    print("\nchoosing the weighted-average mix on validation", flush=True)
    chosen_weight = choose_weight(measure_val, network_val, labels_val)
    print(f"chosen weight (share given to the network): {chosen_weight:.1f}", flush=True)
    builders = {
        winner: lambda measurement, network: measurement,
        "network": lambda measurement, network: network,
        "average": lambda measurement, network: weighted_average(measurement, network, 0.5),
        "weighted-average": lambda measurement, network: weighted_average(measurement, network, chosen_weight),
        "product": lambda measurement, network: product_rule(measurement, network),
        "max-confidence": lambda measurement, network: max_confidence(measurement, network),
    }
    val_fused = {name: build(measure_val, network_val) for name, build in builders.items()}
    print("\nvalidation", flush=True)
    val_rows = []
    for name, values in val_fused.items():
        row = score_row(name, labels_val, values)
        val_rows.append(row)
        print(f"  {name:18} acc {row['accuracy']:.3f}  macro F1 {row['macro_f1']:.3f}", flush=True)
    fixed_names = ["average", "weighted-average", "product", "max-confidence"]
    chosen_rule = max(fixed_names, key=lambda name: float(score_row(name, labels_val, val_fused[name])["macro_f1"]))
    print(f"fixed rule chosen on validation: {chosen_rule}", flush=True)

    test_fused = {name: build(measure_test, network_test) for name, build in builders.items()}
    print("\ntest (scored once)", flush=True)
    test_rows = []
    for name, values in test_fused.items():
        row = score_row(name, labels_test, values)
        test_rows.append(row)
        print(f"  {name:18} acc {row['accuracy']:.3f}  macro F1 {row['macro_f1']:.3f}", flush=True)

    stacker = LogisticRegression(max_iter=2000, random_state=SEED)
    stacker.fit(np.hstack([measure_val, network_val]), labels_val)
    stacked_test = stacker.predict_proba(np.hstack([measure_test, network_test]))
    stacked_row = score_row("stacker", labels_test, stacked_test)
    print(f"  {'stacker':18} acc {stacked_row['accuracy']:.3f}  macro F1 {stacked_row['macro_f1']:.3f}", flush=True)
    np.save(OUT / "stacker_test.npy", stacked_test)

    disagree = measure_test.argmax(1) != network_test.argmax(1)
    n_disagree = int(disagree.sum())
    print(f"\ndisagreement subset: {n_disagree} test cells", flush=True)
    disagree_rows = []
    for name, values in [(winner, measure_test), ("network", network_test), *[(name, test_fused[name]) for name in fixed_names], ("stacker", stacked_test)]:
        correct = int((values[disagree].argmax(1) == labels_test[disagree]).sum())
        disagree_rows.append((name, n_disagree, correct, correct / n_disagree if n_disagree else 0.0))
        print(f"  {name:18} right on {correct}/{n_disagree}", flush=True)

    points, class_rows = review_curve(labels_test, test_fused[chosen_rule])
    n_test = len(labels_test)
    print(f"\nreview option for {chosen_rule}", flush=True)
    for budget in BUDGETS:
        n_review = int(round(budget * n_test))
        accuracy = next(value for kept, value in points if kept == n_test - n_review)
        print(f"  review {n_review:3d} ({budget:.0%})  accuracy {accuracy:.3f}", flush=True)

    write_scores(OUT / "fusion_rules_validation.csv", val_rows)
    write_scores(OUT / "fusion_rules.csv", test_rows)
    write_scores(OUT / "stacking.csv", [*test_rows, stacked_row])
    with (OUT / "fusion_disagreement.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["model", "disagreement_cells", "correct", "fraction", "network_weight", "chosen_rule"])
        for name, n_cells, correct, fraction in disagree_rows:
            writer.writerow([name, n_cells, correct, fraction, chosen_weight, chosen_rule])
    with (OUT / "review_curve.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["kept_cells", "kept_fraction", "accuracy", "rule"])
        for n_kept, accuracy in points:
            writer.writerow([n_kept, n_kept / n_test, accuracy, chosen_rule])
    with (OUT / "review_classes.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["review_budget", "class", "reviewed_cells", "class_cells_in_test", "share_of_review_set", "share_of_class_reviewed"])
        writer.writerows(class_rows)
    with (OUT / "run_notes.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["measurement_model", "network_epoch", "network_weight", "review_rule"])
        writer.writerow([winner, chosen_epoch, chosen_weight, chosen_rule])

    FIGURES.mkdir(parents=True, exist_ok=True)
    plot_review(points, n_test, chosen_rule, OUT / "risk_coverage.png")
    shutil.copyfile(OUT / "risk_coverage.png", FIGURES / "herlev_risk_coverage.png")
    print("saved reports/herlev/", flush=True)


if __name__ == "__main__":
    main()
