import os
import json
import nibabel as nib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm

from nurotrack.paths import (
    DATASET_JSON,
    FIGURES_DIR,
    LABELS_TR_DIR,
    TUMOR_VOLUME_REPORT,
    ensure_project_dirs,
)

ensure_project_dirs()

labels_dir = LABELS_TR_DIR
json_path = DATASET_JSON

label_files = sorted([
    f for f in os.listdir(labels_dir)
    if f.endswith(".nii.gz") and not f.startswith(".")
])

with open(json_path, "r") as f:
    dataset_info = json.load(f)

print("Dataset:", dataset_info.get("name"))
print("Labels:", dataset_info.get("labels"))
print("Total cases:", len(label_files))

records = []

for file_name in tqdm(label_files):
    label_path = os.path.join(labels_dir, file_name)

    label_img = nib.load(label_path)
    label = label_img.get_fdata()

    spacing = label_img.header.get_zooms()
    voxel_volume_mm3 = spacing[0] * spacing[1] * spacing[2]

    edema_voxels = np.sum(label == 1)
    non_enhancing_voxels = np.sum(label == 2)
    enhancing_voxels = np.sum(label == 3)
    whole_tumor_voxels = np.sum(label > 0)

    edema_cm3 = edema_voxels * voxel_volume_mm3 / 1000
    non_enhancing_cm3 = non_enhancing_voxels * voxel_volume_mm3 / 1000
    enhancing_cm3 = enhancing_voxels * voxel_volume_mm3 / 1000
    whole_tumor_cm3 = whole_tumor_voxels * voxel_volume_mm3 / 1000

    records.append({
        "case_id": file_name.replace(".nii.gz", ""),
        "edema_cm3": edema_cm3,
        "non_enhancing_core_cm3": non_enhancing_cm3,
        "enhancing_tumor_cm3": enhancing_cm3,
        "whole_tumor_cm3": whole_tumor_cm3,
        "spacing_x": float(spacing[0]),
        "spacing_y": float(spacing[1]),
        "spacing_z": float(spacing[2]),
    })

df = pd.DataFrame(records)

df.to_csv(TUMOR_VOLUME_REPORT, index=False)

print("\nSaved:", TUMOR_VOLUME_REPORT)

print("\nVolume Statistics")
print("-----------------")
print(df[[
    "edema_cm3",
    "non_enhancing_core_cm3",
    "enhancing_tumor_cm3",
    "whole_tumor_cm3"
]].describe())

print("\nTop 10 largest tumors")
print(df.sort_values("whole_tumor_cm3", ascending=False)[
    ["case_id", "whole_tumor_cm3", "edema_cm3", "non_enhancing_core_cm3", "enhancing_tumor_cm3"]
].head(10))

print("\nTop 10 smallest tumors")
print(df.sort_values("whole_tumor_cm3", ascending=True)[
    ["case_id", "whole_tumor_cm3", "edema_cm3", "non_enhancing_core_cm3", "enhancing_tumor_cm3"]
].head(10))

# Plot whole tumor volume distribution
plt.figure(figsize=(10, 6))
plt.hist(df["whole_tumor_cm3"], bins=30)
plt.xlabel("Whole Tumor Volume (cm³)")
plt.ylabel("Number of Cases")
plt.title("Distribution of Whole Tumor Volume")
plt.tight_layout()
plt.savefig(FIGURES_DIR / "whole_tumor_volume_distribution.png", dpi=200)
plt.show()

# Plot component volumes
plt.figure(figsize=(10, 6))
plt.boxplot([
    df["edema_cm3"],
    df["non_enhancing_core_cm3"],
    df["enhancing_tumor_cm3"],
    df["whole_tumor_cm3"]
], labels=[
    "Edema",
    "Non-enhancing/Core",
    "Enhancing",
    "Whole Tumor"
])
plt.ylabel("Volume (cm³)")
plt.title("Tumor Sub-region Volume Distribution")
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig(FIGURES_DIR / "tumor_subregion_volume_boxplot.png", dpi=200)
plt.show()
