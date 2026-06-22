import os
import hashlib
import nibabel as nib
import pandas as pd
from collections import defaultdict

from nurotrack.paths import (
    DUPLICATE_HASH_REPORT,
    IMAGES_TR_DIR,
    LABELS_TR_DIR,
    ensure_project_dirs,
)

ensure_project_dirs()

images_dir = IMAGES_TR_DIR
labels_dir = LABELS_TR_DIR

image_files = sorted([
    f for f in os.listdir(images_dir)
    if f.endswith(".nii.gz") and not f.startswith(".")
])

label_files = sorted([
    f for f in os.listdir(labels_dir)
    if f.endswith(".nii.gz") and not f.startswith(".")
])

def file_hash_from_nifti(path):
    img = nib.load(path)
    data = img.get_fdata()
    return hashlib.md5(data.tobytes()).hexdigest()

label_hash_map = defaultdict(list)
image_hash_map = defaultdict(list)

print("Checking label-mask duplicates...")

for f in label_files:
    path = os.path.join(labels_dir, f)
    h = file_hash_from_nifti(path)
    case_id = f.replace(".nii.gz", "")
    label_hash_map[h].append(case_id)

print("Checking image-volume duplicates...")

for f in image_files:
    path = os.path.join(images_dir, f)
    h = file_hash_from_nifti(path)
    case_id = f.replace(".nii.gz", "")
    image_hash_map[h].append(case_id)

label_duplicates = {
    h: cases for h, cases in label_hash_map.items()
    if len(cases) > 1
}

image_duplicates = {
    h: cases for h, cases in image_hash_map.items()
    if len(cases) > 1
}

print("\nDuplicate label-mask groups")
print("---------------------------")
if len(label_duplicates) == 0:
    print("No exact duplicate label masks found.")
else:
    for i, cases in enumerate(label_duplicates.values(), 1):
        print(f"Group {i}: {cases}")

print("\nDuplicate image-volume groups")
print("-----------------------------")
if len(image_duplicates) == 0:
    print("No exact duplicate MRI images found.")
else:
    for i, cases in enumerate(image_duplicates.values(), 1):
        print(f"Group {i}: {cases}")

records = []

for h, cases in label_hash_map.items():
    for case in cases:
        records.append({
            "case_id": case,
            "label_hash": h,
            "label_duplicate_group_size": len(cases),
        })

df_label = pd.DataFrame(records)

records = []

for h, cases in image_hash_map.items():
    for case in cases:
        records.append({
            "case_id": case,
            "image_hash": h,
            "image_duplicate_group_size": len(cases),
        })

df_image = pd.DataFrame(records)

df = df_label.merge(df_image, on="case_id", how="inner")
df.to_csv(DUPLICATE_HASH_REPORT, index=False)

print("\nSaved:", DUPLICATE_HASH_REPORT)
