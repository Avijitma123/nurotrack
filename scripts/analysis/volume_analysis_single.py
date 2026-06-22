import os
import nibabel as nib
import numpy as np

from nurotrack.paths import LABELS_TR_DIR

labels_dir = LABELS_TR_DIR

label_files = sorted([
    f for f in os.listdir(labels_dir)
    if f.endswith(".nii.gz") and not f.startswith(".")
])

label_path = os.path.join(labels_dir, label_files[0])

label_img = nib.load(label_path)
label = label_img.get_fdata()

spacing = label_img.header.get_zooms()

voxel_volume_mm3 = spacing[0] * spacing[1] * spacing[2]

print("Case:", label_files[0])
print("Label shape:", label.shape)
print("Voxel spacing:", spacing)
print("Voxel volume:", voxel_volume_mm3, "mm³")
print("Unique labels:", np.unique(label))

edema_voxels = np.sum(label == 1)
non_enhancing_voxels = np.sum(label == 2)
enhancing_voxels = np.sum(label == 3)
whole_tumor_voxels = np.sum(label > 0)

edema_volume_cm3 = edema_voxels * voxel_volume_mm3 / 1000
non_enhancing_volume_cm3 = non_enhancing_voxels * voxel_volume_mm3 / 1000
enhancing_volume_cm3 = enhancing_voxels * voxel_volume_mm3 / 1000
whole_tumor_volume_cm3 = whole_tumor_voxels * voxel_volume_mm3 / 1000

print("\nTumor Volume Report")
print("-------------------")
print(f"Edema volume: {edema_volume_cm3:.2f} cm³")
print(f"Non-enhancing tumor/core volume: {non_enhancing_volume_cm3:.2f} cm³")
print(f"Enhancing tumor volume: {enhancing_volume_cm3:.2f} cm³")
print(f"Whole tumor volume: {whole_tumor_volume_cm3:.2f} cm³")
