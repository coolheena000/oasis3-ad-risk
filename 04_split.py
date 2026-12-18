"""Split the preprocessed scans into train / validation / test (70 / 15 / 15).

  - one scan per person, so nobody can be in two sets
  - scans in EXCLUDE are left out
  - each set gets the same mix of class x scanner
  - among many such random splits, the one with the most similar ages per class
    is kept (only age, class and scanner are used, never model results)

Writes splits.csv (one row per scan, with the path of its .npy file).
Run it once and keep the result: the test set must stay the same for all models.

Usage:  python 04_split.py            # refuses to overwrite splits.csv
        python 04_split.py --force
"""
import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT = Path(__file__).parent
OUT = PROJECT / "splits.csv"
CLASSES = ["CN", "very_mild_AD", "AD_dementia"]
N_TRIES = 500

# All T1w runs of these sessions have poor contrast (grey fluid, grey and white
# matter hard to tell apart), seen in the QC pictures.
EXCLUDE = ["OAS30192_MR_d0293", "OAS30303_MR_d0910",
           "OAS30446_MR_d6989", "OAS30947_MR_d0595"]

# Sonata and Avanto are rare 1.5T scanners, so they share one group
SCANNER_GROUP = {"Sonata": "Sonata_Avanto", "Avanto": "Sonata_Avanto"}


def scanner(session, t1_file):
    f = next((PROJECT / "mri_all" / session).rglob(t1_file.replace(".nii.gz", ".json")))
    return json.loads(f.read_text())["ManufacturersModelName"]


def split(df, seed):
    train, rest = train_test_split(df, test_size=0.30, stratify=df["stratum"], random_state=seed)
    # a group with a single scan left cannot be split: put it with the main scanner of its class
    n = rest["stratum"].map(rest["stratum"].value_counts())
    key = rest["stratum"].where(n >= 2, rest["label_class"] + "|TrioTim")
    val, test = train_test_split(rest, test_size=0.50, stratify=key, random_state=seed)
    s = pd.Series("train", index=df.index)
    s[val.index], s[test.index] = "val", "test"
    return s


def age_gap(df, s):
    """Largest difference in mean age between a set and the whole class."""
    means = df.groupby(["label_class", s])["age"].mean().unstack()
    return means.sub(df.groupby("label_class")["age"].mean(), axis=0).abs().max().max()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="overwrite an existing splits.csv")
    args = ap.parse_args()
    if OUT.exists() and not args.force:
        raise SystemExit("splits.csv already exists. Use --force to replace it.")

    log = pd.read_csv(PROJECT / "preproc" / "preproc_log.csv").drop_duplicates("experiment_id", keep="last")
    log = log[log["status"] == "ok"]
    labels = pd.read_csv(PROJECT / "oasis3_subset_labels.csv").rename(
        columns={"label": "experiment_id", "age at visit": "age"})
    df = log.merge(labels, on="experiment_id", validate="one_to_one")
    df = df[~df["experiment_id"].isin(EXCLUDE)].reset_index(drop=True)
    assert df["subject_id"].is_unique, "a person appears more than once"

    df["npy"] = "preproc/npy128/" + df["experiment_id"] + ".npy"
    assert df["npy"].map(lambda p: (PROJECT / p).exists()).all(), "some .npy files are missing"
    df["target"] = df["label_class"].map(CLASSES.index)
    df["scanner"] = [scanner(s, f) for s, f in zip(df["experiment_id"], df["t1_file"])]
    df["stratum"] = df["label_class"] + "|" + df["scanner"].replace(SCANNER_GROUP)

    best = min(range(N_TRIES), key=lambda seed: age_gap(df, split(df, seed)))
    df["split"] = split(df, best)

    cols = ["experiment_id", "subject_id", "split", "label_class", "target", "CDRTOT", "MMSE", "age", "scanner", "npy"]
    df[cols].to_csv(OUT, index=False)

    order = ["train", "val", "test"]
    print(f"People: {len(df)} | seed {best} | saved {OUT.name}\n")
    print(pd.crosstab(df["label_class"], df["split"]).loc[CLASSES, order], "\n")
    print("Mean age")
    print(df.pivot_table(index="label_class", columns="split", values="age").loc[CLASSES, order].round(1), "\n")
    print(pd.crosstab(df["scanner"], df["split"])[order])


if __name__ == "__main__":
    main()
