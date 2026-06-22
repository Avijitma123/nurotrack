import os
import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt

from nurotrack.paths import FIGURES_DIR, IMAGES_TR_DIR, LABELS_TR_DIR, ensure_project_dirs

ensure_project_dirs()

images_dir = IMAGES_TR_DIR
labels_dir = LABELS_TR_DIR

images = sorted([
    f for f in os.listdir(images_dir)
    if f.endswith(".nii.gz") and not f.startswith(".")
])

labels = sorted([
    f for f in os.listdir(labels_dir)
    if f.endswith(".nii.gz") and not f.startswith(".")
])

print("Number of valid images:", len(images))
print("Number of valid labels:", len(labels))

print("First image:", images[0])
print("First label:", labels[0])

img_path = os.path.join(images_dir, images[0])
label_path = os.path.join(labels_dir, labels[0])

img = nib.load(img_path).get_fdata()
label = nib.load(label_path).get_fdata()

print("Image shape:", img.shape)
print("Label shape:", label.shape)
print("Unique labels:", np.unique(label))

# Find a slice where tumor exists
tumor_slices = np.where(np.sum(label > 0, axis=(0, 1)) > 0)[0]

if len(tumor_slices) > 0:
    slice_id = tumor_slices[len(tumor_slices) // 2]
else:
    slice_id = img.shape[2] // 2

print("Selected slice:", slice_id)

flair = img[:, :, slice_id, 0]
t1 = img[:, :, slice_id, 1]
t1ce = img[:, :, slice_id, 2]
t2 = img[:, :, slice_id, 3]
mask = label[:, :, slice_id]

plt.figure(figsize=(15, 8))

plt.subplot(2, 3, 1)
plt.imshow(flair.T, cmap="gray", origin="lower")
plt.title("FLAIR")
plt.axis("off")

plt.subplot(2, 3, 2)
plt.imshow(t1.T, cmap="gray", origin="lower")
plt.title("T1")
plt.axis("off")

plt.subplot(2, 3, 3)
plt.imshow(t1ce.T, cmap="gray", origin="lower")
plt.title("T1ce")
plt.axis("off")

plt.subplot(2, 3, 4)
plt.imshow(t2.T, cmap="gray", origin="lower")
plt.title("T2")
plt.axis("off")

plt.subplot(2, 3, 5)
plt.imshow(mask.T, cmap="jet", origin="lower")
plt.title("Tumor Label Mask")
plt.axis("off")

plt.subplot(2, 3, 6)
plt.imshow(flair.T, cmap="gray", origin="lower")

masked_tumor = np.ma.masked_where(mask.T == 0, mask.T)
plt.imshow(masked_tumor, cmap="jet", alpha=0.6, origin="lower")
plt.title("FLAIR + Tumor Overlay")
plt.axis("off")

plt.tight_layout()
plt.savefig(FIGURES_DIR / "sample_visualization.png", dpi=200)
plt.show()
