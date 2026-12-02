"""Count SIPaKMeD classes, save ten preview images each, and freeze split.csv.

The split is written only when the class counts match Plissiti et al. (2018).
"""

from __future__ import annotations

import csv
import random
import shutil
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
PREVIEW = ROOT / "reports" / "qc_preview"
COUNTS = ROOT / "reports" / "class_counts.csv"
SPLIT = PROCESSED / "split.csv"

EXPECTED = {
    "Superficial-Intermediate": 831,
    "Parabasal": 787,
    "Koilocytotic": 825,
    "Dyskeratotic": 813,
    "Metaplastic": 793,
}
IMAGE_SUFFIXES = {".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}
SEED = 42
TRAIN, VAL, TEST = 0.70, 0.15, 0.15


def class_from_path(path: Path) -> str | None:
    for part in path.parts:
        token = part.lower()
        if token.startswith("im_"):
            token = token[3:]
        for name in EXPECTED:
            if token == name.lower():
                return name
    return None


def find_images() -> dict[str, list[Path]]:
    grouped: dict[str, list[Path]] = defaultdict(list)
    if not RAW.exists():
        return grouped
    for path in RAW.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        # Cluster fields and cropped cells share a folder. Keep the cropped cells.
        if "cropped" not in {part.lower() for part in path.parts}:
            continue
        label = class_from_path(path)
        if label is None:
            continue
        grouped[label].append(path)
    for label in grouped:
        grouped[label].sort()
    return grouped


def write_previews(grouped: dict[str, list[Path]]) -> None:
    if PREVIEW.exists():
        shutil.rmtree(PREVIEW)
    PREVIEW.mkdir(parents=True)
    for label, paths in grouped.items():
        folder = PREVIEW / label
        folder.mkdir()
        for path in paths[:10]:
            shutil.copy2(path, folder / path.name)


def stratified_split(grouped: dict[str, list[Path]]) -> list[tuple[str, str, str]]:
    rng = random.Random(SEED)
    rows: list[tuple[str, str, str]] = []
    for label in EXPECTED:
        paths = list(grouped.get(label, []))
        rng.shuffle(paths)
        n = len(paths)
        n_val = int(round(n * VAL))
        n_test = int(round(n * TEST))
        n_train = n - n_val - n_test
        assignments = (
            ["train"] * n_train + ["val"] * n_val + ["test"] * n_test
        )
        for path, split in zip(paths, assignments):
            relative = path.relative_to(RAW).as_posix()
            rows.append((relative, label, split))
    rows.sort(key=lambda row: (row[2], row[1], row[0]))
    return rows


def main() -> int:
    grouped = find_images()
    print("class counts")
    ok = True
    for label, expected in EXPECTED.items():
        found = len(grouped.get(label, []))
        status = "ok" if found == expected else "MISMATCH"
        if found != expected:
            ok = False
        print(f"  {label}: {found} (expected {expected}) {status}")
    total = sum(len(v) for v in grouped.values())
    print(f"  total: {total} (expected 4049)")

    if total == 0:
        print()
        print("No cropped cell images are in data/raw yet.")
        print("Download the author's copy:")
        print("  https://www.kaggle.com/datasets/marinaeplissiti/sipakmed")
        print("Unzip it into data/raw, then run this script again.")
        return 2

    COUNTS.parent.mkdir(parents=True, exist_ok=True)
    with COUNTS.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["class_name", "found", "expected"])
        for label, expected in EXPECTED.items():
            writer.writerow([label, len(grouped.get(label, [])), expected])

    write_previews(grouped)
    print(f"saved ten preview images per class in {PREVIEW.relative_to(ROOT)}")

    if not ok:
        print("Split was not written. The class counts do not match the 2018 paper.")
        return 1

    PROCESSED.mkdir(parents=True, exist_ok=True)
    rows = stratified_split(grouped)
    with SPLIT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["filename", "class_name", "split"])
        writer.writerows(rows)
    tally: dict[tuple[str, str], int] = defaultdict(int)
    for _, label, split in rows:
        tally[(split, label)] += 1
    print(f"wrote {SPLIT.relative_to(ROOT)} ({len(rows)} rows, seed {SEED})")
    for split in ("train", "val", "test"):
        n = sum(tally[(split, label)] for label in EXPECTED)
        print(f"  {split}: {n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
