"""Preprocess downloaded OASIS3 T1w scans for deep learning.

For each session in mri_all/ (only fully downloaded ones):
  1. pick one T1w  (run-01, or the only file)
  2. skull strip      HD-BET on Apple GPU (mps)
  3. bias correction  ANTs N4
  4. register to MNI  ANTs AFFINE only (non-linear warping would remove the
                      atrophy differences the model needs to learn)
  5. normalize        z-score inside the brain, background = 0
  6. save             preproc/mni_1mm/<id>.nii.gz   (197x233x189, 1 mm)
                      preproc/npy128/<id>.npy       (128^3 float16, for training)
                      preproc/qc/<id>.png           (3-view picture to eyeball)

Safe to stop and re-run: finished sessions are skipped. Can run while the
download is still going: it only takes sessions that are complete.

Usage:
  python 02_preprocess.py            # all downloaded sessions
  python 02_preprocess.py --limit 5  # quick test
"""
import argparse
import os
import shutil
import tempfile
import time
from pathlib import Path

import ants
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
import torch
from nilearn.datasets import load_mni152_brain_mask, load_mni152_template
from scipy.ndimage import zoom

PROJECT = Path(__file__).parent
RAW = PROJECT / "mri_all"
OUT = PROJECT / "preproc"
LABELS = PROJECT / "oasis3_subset_labels.csv"
SIZE = 128


def pick_t1(session: Path):
    """run-01 if there are several runs, else the only T1w. None if not ready."""
    if (session / "scans").exists():  # still being unzipped by the downloader
        return None
    # skip hippocampus-only slabs: they do not cover the whole brain
    files = sorted(f for f in session.rglob("*T1w.nii.gz") if "acq-hippocampus" not in f.name)
    if not files:
        return None
    run1 = [f for f in files if "run-01" in f.name]
    return run1[0] if run1 else files[0]


def fix_orientation(t1: Path, tmp: Path) -> Path:
    """Give scans without orientation info (old Siemens Vision 1.5T) a correct header.

    In these files qform and sform codes are both 0. The images show that axis 0
    runs front->back and axis 1 runs bottom->top. Axis 2 runs right->left: the
    file does not say so, it was inferred from brain asymmetry (this direction
    matched the other scans better in 12 of 12 scans tested).
    """
    img = nib.load(t1)
    if int(img.header["qform_code"]) or int(img.header["sform_code"]):
        return t1
    if img.shape != (256, 256, 128):
        raise ValueError(f"no orientation info and unknown scan type {img.shape}")
    dx, dy, dz = (float(z) for z in img.header.get_zooms()[:3])
    nx, ny, nz = img.shape
    affine = np.array([[0, 0, -dz, dz * nz / 2],
                       [-dx, 0, 0, dx * nx / 2],
                       [0, dy, 0, -dy * ny / 2],
                       [0, 0, 0, 1]])
    fixed = nib.Nifti1Image(np.asanyarray(img.dataobj), affine)
    fixed.set_qform(affine, code=1)
    fixed.set_sform(affine, code=1)
    out = tmp / "t1_oriented.nii.gz"
    nib.save(fixed, out)
    return out


def get_template():
    tdir = OUT / "template"
    tdir.mkdir(parents=True, exist_ok=True)
    t, m = tdir / "mni152_brain_1mm.nii.gz", tdir / "mni152_mask_1mm.nii.gz"
    if not t.exists():
        load_mni152_template(resolution=1).to_filename(t)
        load_mni152_brain_mask(resolution=1).to_filename(m)
    return ants.image_read(str(t)), ants.image_read(str(m))


def crop_box(mask: np.ndarray, margin=2):
    idx = np.argwhere(mask > 0)
    lo = np.maximum(idx.min(0) - margin, 0)
    hi = np.minimum(idx.max(0) + margin + 1, mask.shape)
    return tuple(slice(a, b) for a, b in zip(lo, hi))


def to_cube(vol: np.ndarray, box, size=SIZE):
    """Crop to the template brain box, pad to a cube (keeps proportions), resize."""
    v = vol[box]
    side = max(v.shape)
    pad = [((side - s) // 2, side - s - (side - s) // 2) for s in v.shape]
    v = np.pad(v, pad)
    return zoom(v, size / side, order=1).astype(np.float16)


def save_qc(vol: np.ndarray, title: str, path: Path):
    x, y, z = (s // 2 for s in vol.shape)
    fig, ax = plt.subplots(1, 3, figsize=(9, 3))
    for a, sl in zip(ax, [vol[x, :, :], vol[:, y, :], vol[:, :, z]]):
        a.imshow(sl.T, cmap="gray", origin="lower"); a.axis("off")
    fig.suptitle(title, fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=80); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="process at most N new sessions")
    args = ap.parse_args()

    for d in ["mni_1mm", "npy128", "qc"]:
        (OUT / d).mkdir(parents=True, exist_ok=True)

    labels = pd.read_csv(LABELS).set_index("label")
    tmpl, tmask = get_template()
    box = crop_box(tmask.numpy())

    todo = []
    for s in sorted(RAW.glob("OAS*_MR_*")):
        if not s.is_dir() or (OUT / "npy128" / f"{s.name}.npy").exists():
            continue
        t1 = pick_t1(s)
        if t1 is not None:
            todo.append((s.name, t1))
    if args.limit:
        todo = todo[: args.limit]
    print(f"Sessions to process: {len(todo)}")
    if not todo:
        return

    from HD_BET.hd_bet_prediction import get_hdbet_predictor, hdbet_predict
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print("HD-BET device:", device)
    predictor = get_hdbet_predictor(use_tta=False, device=device)

    log_path = OUT / "preproc_log.csv"
    for i, (sid, t1) in enumerate(todo, 1):
        t0 = time.time()
        tmp = Path(tempfile.mkdtemp(prefix="pp_"))
        try:
            src = fix_orientation(t1, tmp)

            # 2) skull strip
            bet_out = tmp / "brain.nii.gz"
            hdbet_predict(str(src), str(bet_out), predictor, keep_brain_mask=True)
            mask = ants.image_read(str(tmp / "brain_bet.nii.gz"))

            # 3) N4 on the head, limited to the brain mask
            img = ants.image_read(str(src))
            n4 = ants.n4_bias_field_correction(img, mask=mask)
            brain = n4 * mask

            # 4) affine registration to MNI brain
            reg = ants.registration(fixed=tmpl, moving=brain, type_of_transform="Affine")
            warped = reg["warpedmovout"].numpy()
            wmask = ants.apply_transforms(tmpl, mask, reg["fwdtransforms"],
                                          interpolator="nearestNeighbor").numpy() > 0

            # 5) z-score inside the brain
            vals = warped[wmask]
            warped = np.where(wmask, (warped - vals.mean()) / (vals.std() + 1e-8), 0).astype(np.float32)

            # 6) save
            ants.from_numpy(warped, origin=tmpl.origin, spacing=tmpl.spacing,
                            direction=tmpl.direction).to_file(str(OUT / "mni_1mm" / f"{sid}.nii.gz"))
            np.save(OUT / "npy128" / f"{sid}.npy", to_cube(warped, box))
            lab = labels.loc[sid, "label_class"] if sid in labels.index else "?"
            save_qc(warped, f"{sid} | {lab}", OUT / "qc" / f"{sid}.png")
            # overlap with the template brain: good scans are ~0.96, rotated ones ~0.85
            tm = tmask.numpy() > 0
            dice = 2 * (wmask & tm).sum() / (wmask.sum() + tm.sum())
            status = "ok" if dice > 0.92 else f"check alignment: dice {dice:.2f}"
        except Exception as e:  # keep going, log the problem
            status = f"error: {e}"
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

        sec = time.time() - t0
        row = pd.DataFrame([{"experiment_id": sid, "t1_file": t1.name, "status": status, "seconds": round(sec, 1)}])
        row.to_csv(log_path, mode="a", header=not log_path.exists(), index=False)
        print(f"[{i}/{len(todo)}] {sid} {status} ({sec:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
