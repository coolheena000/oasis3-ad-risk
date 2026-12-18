"""Automatic quality check of the preprocessed scans.

For every preproc/npy128/<id>.npy it computes
  - corr:        correlation with a typical brain (median of 200 random scans)
  - brain_frac:  fraction of non-zero voxels
and writes
  preproc/qc_scores.csv          all scans, worst first, with a flag column
  preproc/qc_review/worst_*.png  contact sheets of the worst scans to look at

Nothing is deleted or changed. Usage:  python 03_qc_check.py
"""
import random
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

PROJECT = Path(__file__).parent
NPY = PROJECT / "preproc" / "npy128"
QC = PROJECT / "preproc" / "qc"
REVIEW = PROJECT / "preproc" / "qc_review"
N_REF = 200      # scans used to build the reference brain
N_SHOW = 96      # worst scans put on contact sheets


def load(f):
    return np.load(f)[::2, ::2, ::2].astype(np.float32)  # 64^3 is enough for QC


def corr(a, b):
    a = a - a.mean(); b = b - b.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-8))


files = sorted(NPY.glob("*.npy"))
print("Scans:", len(files))

random.seed(0)
ref_files = random.sample(files, min(N_REF, len(files)))
ref = np.median(np.stack([load(f) for f in ref_files]), axis=0)

rows = []
for i, f in enumerate(files, 1):
    v = load(f)
    rows.append({"experiment_id": f.stem, "corr": round(corr(v, ref), 4),
                 "brain_frac": round(float((v != 0).mean()), 4),
                 "finite": bool(np.isfinite(v).all())})
    if i % 200 == 0:
        print(f"  {i}/{len(files)}")

df = pd.DataFrame(rows)
med_c, med_b = df["corr"].median(), df["brain_frac"].median()
mad_c = (df["corr"] - med_c).abs().median() * 1.4826 + 1e-6
mad_b = (df["brain_frac"] - med_b).abs().median() * 1.4826 + 1e-6
df["flag"] = ((df["corr"] < med_c - 4 * mad_c) | ((df["brain_frac"] - med_b).abs() > 4 * mad_b)
              | ~df["finite"])
df = df.sort_values("corr").reset_index(drop=True)
df.to_csv(PROJECT / "preproc" / "qc_scores.csv", index=False)

print(f"\nMedian corr {med_c:.3f} | median brain fraction {med_b:.3f}")
print(f"Flagged for review: {int(df['flag'].sum())} of {len(df)}")
print("\nWorst 15:")
print(df.head(15).to_string(index=False))

# contact sheets of the worst scans (uses the QC pictures made during preprocessing)
REVIEW.mkdir(exist_ok=True)
worst = df.head(N_SHOW)["experiment_id"].tolist()
per_sheet, cols = 24, 2
for s in range(0, len(worst), per_sheet):
    ids = [w for w in worst[s:s + per_sheet] if (QC / f"{w}.png").exists()]
    if not ids:
        continue
    ims = [Image.open(QC / f"{w}.png").convert("RGB") for w in ids]
    w, h = ims[0].size
    sheet = Image.new("RGB", (w * cols, h * ((len(ims) + cols - 1) // cols)), "white")
    for k, im in enumerate(ims):
        sheet.paste(im, ((k % cols) * w, (k // cols) * h))
    out = REVIEW / f"worst_{s // per_sheet + 1}.png"
    sheet.save(out)
    print("saved", out.relative_to(PROJECT))
