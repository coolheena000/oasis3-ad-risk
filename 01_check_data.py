from pathlib import Path
import pandas as pd
import nibabel as nib
import matplotlib.pyplot as plt

PROJECT = Path(__file__).parent
SCANS = PROJECT / "clinical_data" / "OASIS3_data_files" / "SCANS"

# 1) MRI list + CDR labels jodo
mr = pd.read_csv(SCANS / "MRI-json/csv/OASIS3_MR_json.csv", low_memory=False)
t1 = mr[mr["scan category"] == "T1w"][["subject_id", "label"]].drop_duplicates("label")
t1["mr_day"] = t1["label"].str.extract(r"_d(\d+)").astype(int)

cdr = pd.read_csv(SCANS / "UDSb4/csv/OASIS3_UDSb4_cdr.csv")
cdr = cdr[["OASISID", "days_to_visit", "CDRTOT", "MMSE", "age at visit"]].dropna(subset=["CDRTOT"])

x = t1.merge(cdr, left_on="subject_id", right_on="OASISID")
x["gap"] = (x["days_to_visit"] - x["mr_day"]).abs()
x = x.sort_values("gap").drop_duplicates("label")
x = x[x["gap"] <= 365]

# Har participant ka ek MRI (sabse zyada CDR wala)
one = x.sort_values(["subject_id", "CDRTOT", "mr_day"], ascending=[True, False, True]).drop_duplicates("subject_id")
one["label_class"] = pd.cut(one["CDRTOT"], [-1, 0, 0.5, 5], labels=["CN", "very_mild_AD", "AD_dementia"])

one.to_csv(PROJECT / "oasis3_subset_labels.csv", index=False)
one[["label"]].rename(columns={"label": "experiment_id"}).to_csv(PROJECT / "download_subset_ids.csv", index=False)
print("Participants:", len(one))
print(one["label_class"].value_counts())

# 2) Ek test MRI dikhao
files = sorted((PROJECT / "mri_test").rglob("*T1w.nii.gz"))
img = nib.load(str(files[0]))
data = img.get_fdata()
print("\nFile:", files[0].name, "| Shape:", data.shape)

x0, y0, z0 = (s // 2 for s in data.shape[:3])
fig, ax = plt.subplots(1, 3, figsize=(12, 4))
ax[0].imshow(data[x0, :, :].T, cmap="gray", origin="lower"); ax[0].set_title("Sagittal")
ax[1].imshow(data[:, y0, :].T, cmap="gray", origin="lower"); ax[1].set_title("Coronal")
ax[2].imshow(data[:, :, z0].T, cmap="gray", origin="lower"); ax[2].set_title("Axial")
for a in ax: a.axis("off")
plt.tight_layout(); plt.show()