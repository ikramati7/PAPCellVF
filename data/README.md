# Data

Raw images are **not** stored in git.

## SIPaKMeD

Download the isolated-cell images from the authors, cited in [`docs/PLAN.md`](../docs/PLAN.md):

Plissiti et al. (2018), https://doi.org/10.1109/ICIP.2018.8451588

Practical download: https://www.kaggle.com/datasets/marinaeplissiti/sipakmed

University of Ioannina page: https://www.cs.uoi.gr/~marina/sipakmed.html

Unzip into `data/raw/` and keep it out of git. Then:

```text
python scripts/prepare_split.py
```

That writes `data/processed/split.csv` only if the class counts are 831, 787, 825, 813, and 793.

Columns:

```text
filename,class_name,split
```

`split` is `train`, `val`, or `test`.

## Herlev

Official 2005 archive (`smear2005.zip`):

https://mde-lab.aegean.gr/images/stories/docs/smear2005.zip

Place the zip in `data/raw/`, then:

```text
python scripts/prepare_herlev.py
```

That unpacks under `data/raw/herlev/`, checks 917 cells across seven classes, and writes `data/processed/herlev_split.csv` (643 / 137 / 137). Segmentation masks (`*-d.bmp`) are ignored.

Then run:

```text
python scripts/herlev_study.py
```

Scores land in `reports/herlev/`. Do not commit the raw images or the zip.
