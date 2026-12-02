"""Review option for the product-rule fusion.

Sorts cells by the product rule's top probability. The least confident
cells are the ones marked for review. Accuracy is computed on the cells
that remain. The curve is the test split. Two review budgets, 10% and
20% of cells, are fixed in advance and are not chosen from the test scores.

Run:
    conda activate practice_ai
    python scripts/review_option.py
"""

from __future__ import annotations

import csv
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ZOO = ROOT / "reports" / "zoo"
OUT = ROOT / "reports"
FIGURES = ROOT / "docs" / "figures"
CLASSES = [
    "Superficial-Intermediate",
    "Parabasal",
    "Koilocytotic",
    "Dyskeratotic",
    "Metaplastic",
]
BUDGETS = (0.10, 0.20)
MIN_KEPT = 0.50


def product_rule(measurement: np.ndarray, network: np.ndarray) -> np.ndarray:
    combined = measurement * network
    total = combined.sum(axis=1, keepdims=True)
    total = np.where(total < 1e-12, 1.0, total)
    return combined / total


def kept_accuracy(labels: np.ndarray, predicted: np.ndarray, confidence: np.ndarray) -> list[tuple[int, float]]:
    """Accuracy after dropping the least confident cells, from half kept to all kept."""
    order = np.argsort(confidence, kind="mergesort")
    n_cells = len(labels)
    start = int(np.ceil(MIN_KEPT * n_cells))
    rows = []
    for n_kept in range(start, n_cells + 1):
        kept = order[-n_kept:]
        accuracy = float((predicted[kept] == labels[kept]).mean())
        rows.append((n_kept, accuracy))
    return rows


def class_table(
    labels: np.ndarray, confidence: np.ndarray, budget: float
) -> list[tuple[str, int, int, float, float]]:
    n_cells = len(labels)
    n_review = int(round(budget * n_cells))
    reviewed = np.argsort(confidence, kind="mergesort")[:n_review]
    reviewed_labels = labels[reviewed]
    rows = []
    for class_index, name in enumerate(CLASSES):
        in_review = int((reviewed_labels == class_index).sum())
        in_test = int((labels == class_index).sum())
        share_of_review = in_review / n_review if n_review else 0.0
        share_of_class = in_review / in_test if in_test else 0.0
        rows.append((name, in_review, in_test, share_of_review, share_of_class))
    return rows


def plot_curve(points: list[tuple[int, float]], n_cells: int, path: Path) -> None:
    fractions = [n_kept / n_cells for n_kept, _ in points]
    accuracies = [accuracy for _, accuracy in points]
    figure, axis = plt.subplots(figsize=(6.4, 4.6))
    axis.plot(fractions, accuracies, color="#1f4e79", linewidth=1.8, label="product rule")
    noted = []
    for budget in BUDGETS:
        n_kept = n_cells - int(round(budget * n_cells))
        match = [accuracy for kept, accuracy in points if kept == n_kept]
        if match:
            axis.scatter([n_kept / n_cells], match, color="#1f4e79", zorder=3)
            noted.append(f"{int(budget * 100)}% reviewed: {match[0]:.3f}")
    axis.axhline(
        accuracies[-1],
        color="0.55",
        linestyle="--",
        linewidth=1,
        label=f"all cells kept ({accuracies[-1]:.3f})",
    )
    axis.text(0.52, 0.952, "\n".join(noted), fontsize=8, color="#1f4e79", va="bottom")
    axis.legend(frameon=False, loc="lower left")
    axis.set_xlim(MIN_KEPT, 1.0)
    low = min(accuracies) - 0.01
    high = max(max(accuracies) + 0.01, accuracies[-1] + 0.02)
    axis.set_ylim(low, min(1.0, high))
    axis.set_xlabel("Fraction of test cells kept")
    axis.set_ylabel("Accuracy on kept cells")
    axis.set_title("Review option, product rule, test split")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main() -> None:
    labels = np.load(ZOO / "labels_test.npy")
    probabilities = product_rule(np.load(ZOO / "mlp_test.npy"), np.load(ZOO / "network_test.npy"))
    confidence = probabilities.max(axis=1)
    predicted = probabilities.argmax(axis=1)
    n_cells = len(labels)
    full_accuracy = float((predicted == labels).mean())
    print(f"product rule on all {n_cells} test cells: accuracy {full_accuracy:.3f}", flush=True)

    points = kept_accuracy(labels, predicted, confidence)
    print("\naccuracy on kept cells:", flush=True)
    for budget in BUDGETS:
        n_review = int(round(budget * n_cells))
        n_kept = n_cells - n_review
        accuracy = next(value for kept, value in points if kept == n_kept)
        print(f"  review {n_review:3d} ({budget:.0%})  keep {n_kept:3d}  accuracy {accuracy:.3f}", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    with (OUT / "review_curve.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["kept_cells", "kept_fraction", "accuracy"])
        for n_kept, accuracy in points:
            writer.writerow([n_kept, n_kept / n_cells, accuracy])

    class_rows = []
    print("\nclasses sent to review (true labels):", flush=True)
    for budget in BUDGETS:
        print(f"  budget {budget:.0%}", flush=True)
        for name, in_review, in_test, share_of_review, share_of_class in class_table(labels, confidence, budget):
            class_rows.append(
                (budget, name, in_review, in_test, share_of_review, share_of_class)
            )
            print(
                f"    {name:28} {in_review:3d} of {in_test:3d}  "
                f"{share_of_review:.1%} of the review set  "
                f"{share_of_class:.1%} of that class",
                flush=True,
            )
    with (OUT / "review_classes.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "review_budget",
                "class",
                "reviewed_cells",
                "class_cells_in_test",
                "share_of_review_set",
                "share_of_class_reviewed",
            ]
        )
        writer.writerows(class_rows)

    plot_curve(points, n_cells, OUT / "risk_coverage.png")
    shutil.copyfile(OUT / "risk_coverage.png", FIGURES / "risk_coverage.png")
    print("\nsaved reports/risk_coverage.png and reports/review_classes.csv", flush=True)


if __name__ == "__main__":
    main()
