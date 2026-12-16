"""Make CSVs of the sessions not downloaded yet, split into N parts for parallel downloads.

Usage: python make_remaining.py [N]   (default N=4)
"""
import shutil
import sys
from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).parent
OUT = PROJECT / "mri_all"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 4

ids = pd.read_csv(PROJECT / "download_subset_ids.csv")["experiment_id"]

done = []
for d in OUT.glob("OAS*_MR_*"):
    if d.suffix == ".zip":
        d.unlink()  # leftover partial zip
        continue
    complete = d.is_dir() and not (d / "scans").exists() and any(d.rglob("*.nii.gz"))
    if complete:
        done.append(d.name)
    else:
        shutil.rmtree(d)  # half-finished session: delete so it is downloaded again
        print("removed incomplete:", d.name)

remaining = ids[~ids.isin(done)].reset_index(drop=True)
print(f"done: {len(done)} | remaining: {len(remaining)}")

for i in range(N):
    part = remaining[i::N]
    f = PROJECT / f"remaining_part{i + 1}.csv"
    part.to_frame("experiment_id").to_csv(f, index=False)
    print(f"{f.name}: {len(part)} sessions")
