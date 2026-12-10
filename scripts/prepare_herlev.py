"""Freeze a stratified split of the Herlev Pap-smear benchmark.

Uses the 2005 database (smear2005.zip, 917 cells, seven classes).
Segmentation masks, the files whose names end in -d, are not cells.
The split is written only when the class counts match Jantzen et al.

Download, if data/raw/smear2005.zip is not there yet:
    https://mde-lab.aegean.gr/images/stories/docs/smear2005.zip

Run:
    conda activate practice_ai
    python scripts/prepare_herlev.py
"""

from __future__ import annotations

import csv
import random
import zipfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
ZIP_PATH = RAW / "smear2005.zip"
UNPACKED = RAW / "herlev"
SPLIT = ROOT / "data" / "processed" / "herlev_split.csv"
COUNTS = ROOT / "reports" / "herlev" / "class_counts.csv"

# Counts from the 2005 Herlev benchmark, 917 cells.
EXPECTED = {
    "normal_superficial": 74,
    "normal_intermediate": 70,
    "normal_columnar": 98,
    "light_dysplastic": 182,
    "moderate_dysplastic": 146,
    "severe_dysplastic": 197,
    "carcinoma_in_situ": 150,
}
ALIASES = {
    "normal_superficial": "normal_superficial",
    "normal_superficiel": "normal_superficial",
    "superficial": "normal_superficial",
    "normal_intermediate": "normal_intermediate",
    "intermediate": "normal_intermediate",
    "normal_columnar": "normal_columnar",
    "columnar": "normal_columnar",
    "light_dysplastic": "light_dysplastic",
    "mild_dysplastic": "light_dysplastic",
    "mild_dysplasia": "light_dysplastic",
    "moderate_dysplastic": "moderate_dysplastic",
    "moderate_dysplasia": "moderate_dysplastic",
    "severe_dysplastic": "severe_dysplastic",
    "severe_dysplasia": "severe_dysplastic",
    "carcinoma_in_situ": "carcinoma_in_situ",
    "carcinoma": "carcinoma_in_situ",
}
IMAGE_SUFFIXES = {".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}
SEED = 42
TRAIN, VAL, TEST = 0.70, 0.15, 0.15


def canonical_class(name: str) -> str | None:
    token = name.lower().replace(" ", "_").replace("-", "_")
    return ALIASES.get(token)


def unpack() -> None:
    if any(UNPACKED.rglob("*.bmp")) or any(UNPACKED.rglob("*.BMP")):
        return
    if not ZIP_PATH.exists():
        raise SystemExit(
            "Missing data/raw/smear2005.zip. Download it from "
            "https://mde-lab.aegean.gr/images/stories/docs/smear2005.zip"
        )
    UNPACKED.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ZIP_PATH) as archive:
        archive.extractall(UNPACKED)
    print(f"unpacked {ZIP_PATH.name} into {UNPACKED}", flush=True)


def is_cell_image(path: Path) -> bool:
    if path.suffix.lower() not in IMAGE_SUFFIXES:
        return False
    # The benchmark stores a segmentation mask beside each cell, named *-d.bmp.
    return not path.stem.lower().endswith("-d")


def find_images() -> dict[str, list[Path]]:
    grouped: dict[str, list[Path]] = defaultdict(list)
    unknown: dict[str, int] = defaultdict(int)
    for path in UNPACKED.rglob("*"):
        if not path.is_file() or not is_cell_image(path):
            continue
        label = canonical_class(path.parent.name)
        if label is None:
            unknown[path.parent.name] += 1
            continue
        grouped[label].append(path)
    for label in grouped:
        grouped[label].sort()
    if unknown:
        print("folders that are not a Herlev class:", flush=True)
        for name, count in sorted(unknown.items()):
            print(f"  {name}: {count}", flush=True)
    return grouped


def stratified_split(grouped: dict[str, list[Path]]) -> list[tuple[str, str, str]]:
    rng = random.Random(SEED)
    rows: list[tuple[str, str, str]] = []
    for label in EXPECTED:
        paths = list(grouped.get(label, []))
        rng.shuffle(paths)
        n_cells = len(paths)
        n_val = int(round(n_cells * VAL))
        n_test = int(round(n_cells * TEST))
        n_train = n_cells - n_val - n_test
        assignments = ["train"] * n_train + ["val"] * n_val + ["test"] * n_test
        for path, split in zip(paths, assignments):
            relative = path.relative_to(RAW).as_posix()
            rows.append((relative, label, split))
    rows.sort(key=lambda row: (row[2], row[1], row[0]))
    return rows


def main() -> int:
    unpack()
    grouped = find_images()
    print("class counts", flush=True)
    ok = True
    for label, expected in EXPECTED.items():
        found = len(grouped.get(label, []))
        if found != expected:
            ok = False
        status = "ok" if found == expected else "MISMATCH"
        print(f"  {label}: {found} (expected {expected}) {status}", flush=True)
    total = sum(len(paths) for paths in grouped.values())
    print(f"  total: {total} (expected 917)", flush=True)
    if not ok or total != 917:
        print("split not written", flush=True)
        return 2

    rows = stratified_split(grouped)
    SPLIT.parent.mkdir(parents=True, exist_ok=True)
    with SPLIT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["filename", "class_name", "split"])
        writer.writerows(rows)
    COUNTS.parent.mkdir(parents=True, exist_ok=True)
    with COUNTS.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["class_name", "found", "expected"])
        for label, expected in EXPECTED.items():
            writer.writerow([label, len(grouped[label]), expected])
    counts = {"train": 0, "val": 0, "test": 0}
    for _, _, split in rows:
        counts[split] += 1
    print(
        f"wrote {SPLIT.relative_to(ROOT)} "
        f"(train {counts['train']}, val {counts['val']}, test {counts['test']})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
