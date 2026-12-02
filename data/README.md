# Data

SIPaKMeD is not stored in git.

Download the isolated-cell images from the authors, cited in [`docs/PLAN.md`](../docs/PLAN.md):

Plissiti et al. (2018), https://doi.org/10.1109/ICIP.2018.8451588

The author’s Kaggle copy is the practical download: https://www.kaggle.com/datasets/marinaeplissiti/sipakmed

The University of Ioannina page is https://www.cs.uoi.gr/~marina/sipakmed.html. From some networks that server sends the archives at only a few kilobytes per second.

Unzip the download into `data/raw/` and keep it out of git. Then run:

```text
python scripts/prepare_split.py
```

The script counts the five classes, copies ten images from each class into `reports/qc_preview/`, and writes `data/processed/split.csv` only if the counts are 831, 787, 825, 813, and 793.

Columns for that file:

```text
filename,class_name,split
```

`split` is `train`, `val`, or `test`.
