"""
Step 2: FreeSurfer baseline (MRI download ka wait kiye bina)

FreeSurfer ne har MRI se brain volumes/thickness pehle se nikaal diye hain
(hippocampus, cortex, ventricles, ...). Yeh script:
  1. Har FreeSurfer session ko sabse paas wale CDR visit (1 saal ke andar) se jodti hai
  2. Har participant ka ek session leti hai
  3. Random Forest train karti hai (5-fold cross-validation)
     - Task A: CN vs Impaired (CDR 0 vs CDR >= 0.5)
     - Task B: 3 classes (CN / very mild AD / AD dementia)
  4. Results "results/" folder mein save karti hai

Chalane ke liye (terminal mein):  python 02_freesurfer_baseline.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # plots file mein save honge, window nahi khulegi
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score, roc_auc_score,
                             ConfusionMatrixDisplay)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

PROJECT = Path(__file__).parent
SCANS = PROJECT / "clinical_data" / "OASIS3_data_files" / "SCANS"
OUT = PROJECT / "results"
OUT.mkdir(exist_ok=True)
SEED = 42

# ---------- 1. Data load ----------
fs = pd.read_csv(SCANS / "FS/csv/OASIS3_Freesurfer_output.csv")
fs = fs[fs["FS QC Status"].str.lower().str.startswith("passed")].copy()   # quality check pass wale
fs["mr_day"] = fs["MR_session"].str.extract(r"_d(\d+)").astype(int)

cdr = pd.read_csv(SCANS / "UDSb4/csv/OASIS3_UDSb4_cdr.csv")
cdr = cdr[["OASISID", "days_to_visit", "CDRTOT", "age at visit"]].dropna(subset=["CDRTOT"])

demo = pd.read_csv(SCANS / "demo/csv/OASIS3_demographics.csv")[["OASISID", "GENDER", "EDUC"]]

# ---------- 2. FreeSurfer session <-> CDR visit match ----------
x = fs.merge(cdr, left_on="Subject", right_on="OASISID")
x = x.copy()
x["gap"] = (x["days_to_visit"] - x["mr_day"]).abs()
x = x.sort_values("gap").drop_duplicates("MR_session")
x = x[x["gap"] <= 365]

# Har participant ka ek session (sabse zyada CDR wala, taaki dementia cases na chhootein)
x = (x.sort_values(["Subject", "CDRTOT", "mr_day"], ascending=[True, False, True])
       .drop_duplicates("Subject"))
x = x.merge(demo, on="OASISID", how="left").copy()
print(f"Participants used: {len(x)}")

# ---------- 3. Features ----------
id_cols = {"Subject", "MR_session", "FS_FSDATA ID", "Subject_accession",
           "Freesurfer_accession", "FS QC Status", "version", "OASISID",
           "days_to_visit", "CDRTOT", "gap", "mr_day"}
fs_feats = [c for c in fs.columns if c not in id_cols and pd.api.types.is_numeric_dtype(fs[c])]
X = x[fs_feats].copy()  # copy = fast, saaf DataFrame
# Head size ka asar hatane ke liye volumes ko IntraCranialVol se divide karo
vol_cols = [c for c in fs_feats if "Vol" in c or "volume" in c]
vol_cols = [c for c in vol_cols if c != "IntraCranialVol"]
X[vol_cols] = X[vol_cols].div(x["IntraCranialVol"], axis=0)
extra = pd.DataFrame({"age": x["age at visit"].values,
                      "sex": x["GENDER"].values,
                      "educ": x["EDUC"].values}, index=X.index)
X = pd.concat([X, extra], axis=1)
X = X.copy().fillna(X.median(numeric_only=True))
print(f"Features: {X.shape[1]}")

y_bin = (x["CDRTOT"] >= 0.5).astype(int).values           # 0 = CN, 1 = Impaired
y_3 = pd.cut(x["CDRTOT"], [-1, 0, 0.5, 5], labels=[0, 1, 2]).astype(int).values
names_3 = ["CN", "very_mild_AD", "AD_dementia"]

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
rf = RandomForestClassifier(n_estimators=500, class_weight="balanced",
                            random_state=SEED, n_jobs=-1)

lines = []
def log(s=""):
    print(s)
    lines.append(s)

# ---------- 4A. Binary ----------
proba = cross_val_predict(rf, X, y_bin, cv=cv, method="predict_proba")[:, 1]
pred = (proba >= 0.5).astype(int)
log("=== Task A: CN vs Impaired (CDR 0 vs >= 0.5) ===")
log(f"Class counts: CN={np.sum(y_bin==0)}, Impaired={np.sum(y_bin==1)}")
log(f"Balanced accuracy: {balanced_accuracy_score(y_bin, pred):.3f}")
log(f"ROC AUC:           {roc_auc_score(y_bin, proba):.3f}")
log(f"Macro F1:          {f1_score(y_bin, pred, average='macro'):.3f}")
log(classification_report(y_bin, pred, target_names=["CN", "Impaired"]))
ConfusionMatrixDisplay(confusion_matrix(y_bin, pred), display_labels=["CN", "Impaired"]).plot(cmap="Blues")
plt.title("FreeSurfer RF: CN vs Impaired"); plt.tight_layout()
plt.savefig(OUT / "cm_binary.png", dpi=150); plt.close()

# ---------- 4B. 3-class ----------
pred3 = cross_val_predict(rf, X, y_3, cv=cv)
log("=== Task B: CN / very mild AD / AD dementia ===")
log(f"Balanced accuracy: {balanced_accuracy_score(y_3, pred3):.3f}")
log(f"Macro F1:          {f1_score(y_3, pred3, average='macro'):.3f}")
log(classification_report(y_3, pred3, target_names=names_3))
ConfusionMatrixDisplay(confusion_matrix(y_3, pred3), display_labels=names_3).plot(cmap="Blues")
plt.title("FreeSurfer RF: 3 classes"); plt.tight_layout()
plt.savefig(OUT / "cm_3class.png", dpi=150); plt.close()

# ---------- 5. Sabse important features ----------
rf.fit(X, y_bin)
imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
log("=== Top 15 features (CN vs Impaired) ===")
log(imp.head(15).round(4).to_string())
imp.head(15)[::-1].plot.barh(figsize=(7, 6))
plt.title("Top 15 FreeSurfer features"); plt.tight_layout()
plt.savefig(OUT / "top_features.png", dpi=150); plt.close()

(OUT / "freesurfer_baseline_results.txt").write_text("\n".join(lines))
x[["Subject", "MR_session", "CDRTOT"]].to_csv(OUT / "freesurfer_sessions_used.csv", index=False)
print(f"\nSaved: results/ folder (txt + 3 PNG plots)")
