import os
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from nurotrack.paths import FIGURES_DIR, IMAGES_TR_DIR, LABELS_TR_DIR, ensure_project_dirs


# -------------------------------------------------------
# Dataset path
# -------------------------------------------------------
ensure_project_dirs()

images_dir = IMAGES_TR_DIR
labels_dir = LABELS_TR_DIR

# Choose one case
CASE_ID = "BRATS_001"


# -------------------------------------------------------
# Class information
# -------------------------------------------------------
CLASS_INFO = {
    0: {
        "name": "Background",
        "description": "Non-tumor / normal region",
        "modality": "FLAIR",
        "modality_index": 0,
        "color": "gray",
    },
    1: {
        "name": "Edema",
        "description": "Swelling/fluid around tumor",
        "modality": "FLAIR",
        "modality_index": 0,
        "color": "cyan",
    },
    2: {
        "name": "Non-enhancing tumor / core",
        "description": "Tumor core or non-enhancing tumor tissue",
        "modality": "T1ce",
        "modality_index": 2,
        "color": "yellow",
    },
    3: {
        "name": "Enhancing tumor",
        "description": "Contrast-enhancing active tumor region",
        "modality": "T1ce",
        "modality_index": 2,
        "color": "red",
    },
}


# -------------------------------------------------------
# Helper functions
# -------------------------------------------------------
def normalize_for_display(slice_2d):
    """
    Normalize MRI slice for better visualization.
    """
    x = slice_2d.astype(np.float32)

    nonzero = x[x > 0]

    if len(nonzero) > 0:
        low, high = np.percentile(nonzero, [1, 99])
    else:
        low, high = np.percentile(x, [1, 99])

    x = np.clip(x, low, high)
    x = (x - x.min()) / (x.max() - x.min() + 1e-8)

    return x


def find_best_slice_for_class(label, class_id):
    """
    Find axial slice where a class has maximum number of pixels.
    """
    if class_id == 0:
        # Background exists everywhere, so use slice with maximum tumor area
        tumor_pixels_per_slice = np.sum(label > 0, axis=(0, 1))
        if tumor_pixels_per_slice.max() > 0:
            return int(np.argmax(tumor_pixels_per_slice))
        return label.shape[2] // 2

    class_pixels_per_slice = np.sum(label == class_id, axis=(0, 1))

    if class_pixels_per_slice.max() == 0:
        return None

    return int(np.argmax(class_pixels_per_slice))


def overlay_class(base_slice, label_slice, class_id, color):
    """
    Show MRI base slice with only selected class overlaid.
    """
    plt.imshow(base_slice.T, cmap="gray", origin="lower")

    class_mask = label_slice == class_id

    if np.sum(class_mask) > 0:
        masked = np.ma.masked_where(~class_mask.T, class_mask.T)
        plt.imshow(
            masked,
            cmap=ListedColormap([color]),
            alpha=0.60,
            origin="lower"
        )


# -------------------------------------------------------
# Load image and label
# -------------------------------------------------------
image_path = os.path.join(images_dir, CASE_ID + ".nii.gz")
label_path = os.path.join(labels_dir, CASE_ID + ".nii.gz")

if not os.path.exists(image_path):
    raise FileNotFoundError(f"Image not found: {image_path}")

if not os.path.exists(label_path):
    raise FileNotFoundError(f"Label not found: {label_path}")

image = nib.load(image_path).get_fdata()
label = nib.load(label_path).get_fdata().astype(np.uint8)

print("Case:", CASE_ID)
print("Image shape:", image.shape)
print("Label shape:", label.shape)
print("Unique labels:", np.unique(label))

# Handle channel-last or channel-first format
# Expected MSD format: H, W, D, 4
if image.shape[-1] == 4:
    image_4d = image
elif image.shape[0] == 4:
    image_4d = np.moveaxis(image, 0, -1)
else:
    raise ValueError("Could not identify 4 MRI modalities in image shape.")


# -------------------------------------------------------
# Print voxel count for each class
# -------------------------------------------------------
print("\nVoxel count per class")
print("---------------------")

for class_id, info in CLASS_INFO.items():
    count = int(np.sum(label == class_id))
    volume_cm3 = count / 1000.0  # voxel spacing is usually 1mm³ in this dataset

    print(
        f"{class_id} | {info['name']}: "
        f"{count} voxels, approx {volume_cm3:.2f} cm³"
    )


# -------------------------------------------------------
# Figure 1: visualize each class separately
# -------------------------------------------------------
fig, axes = plt.subplots(4, 3, figsize=(15, 18))

for row, (class_id, info) in enumerate(CLASS_INFO.items()):
    best_slice = find_best_slice_for_class(label, class_id)

    if best_slice is None:
        for col in range(3):
            axes[row, col].axis("off")
        axes[row, 1].text(
            0.5,
            0.5,
            f"Class {class_id}: {info['name']}\nNot present in this case",
            ha="center",
            va="center",
            fontsize=14
        )
        continue

    modality_idx = info["modality_index"]
    modality_name = info["modality"]

    mri_slice = image_4d[:, :, best_slice, modality_idx]
    mri_slice = normalize_for_display(mri_slice)

    label_slice = label[:, :, best_slice]
    class_mask = (label_slice == class_id).astype(np.uint8)

    # Column 1: MRI slice
    axes[row, 0].imshow(mri_slice.T, cmap="gray", origin="lower")
    axes[row, 0].set_title(
        f"{info['modality']} slice {best_slice}\nfor {info['name']}"
    )
    axes[row, 0].axis("off")

    # Column 2: class mask
    axes[row, 1].imshow(class_mask.T, cmap="gray", origin="lower")
    axes[row, 1].set_title(
        f"Class {class_id} mask\n{info['name']}"
    )
    axes[row, 1].axis("off")

    # Column 3: overlay
    axes[row, 2].imshow(mri_slice.T, cmap="gray", origin="lower")

    if class_id == 0:
        # Background is huge, so show it lightly
        masked_bg = np.ma.masked_where(class_mask.T == 0, class_mask.T)
        axes[row, 2].imshow(
            masked_bg,
            cmap=ListedColormap(["lightgray"]),
            alpha=0.35,
            origin="lower"
        )
    else:
        masked_class = np.ma.masked_where(class_mask.T == 0, class_mask.T)
        axes[row, 2].imshow(
            masked_class,
            cmap=ListedColormap([info["color"]]),
            alpha=0.65,
            origin="lower"
        )

    axes[row, 2].set_title(
        f"Overlay: {info['name']}\n{info['description']}"
    )
    axes[row, 2].axis("off")

plt.tight_layout()

out_path = FIGURES_DIR / f"{CASE_ID}_class_wise_visualization.png"
plt.savefig(out_path, dpi=200)
plt.show()

print("\nSaved:", out_path)


# -------------------------------------------------------
# Figure 2: all tumor classes on one slice
# -------------------------------------------------------
tumor_pixels_per_slice = np.sum(label > 0, axis=(0, 1))
tumor_slice = int(np.argmax(tumor_pixels_per_slice))

flair = image_4d[:, :, tumor_slice, 0]
flair = normalize_for_display(flair)

label_slice = label[:, :, tumor_slice]

plt.figure(figsize=(8, 8))
plt.imshow(flair.T, cmap="gray", origin="lower")

for class_id in [1, 2, 3]:
    info = CLASS_INFO[class_id]
    class_mask = label_slice == class_id

    if np.sum(class_mask) == 0:
        continue

    masked_class = np.ma.masked_where(~class_mask.T, class_mask.T)
    plt.imshow(
        masked_class,
        cmap=ListedColormap([info["color"]]),
        alpha=0.65,
        origin="lower"
    )

plt.title(
    f"{CASE_ID}: All tumor classes overlay on FLAIR\n"
    "Cyan=Edema, Yellow=Non-enhancing/Core, Red=Enhancing"
)
plt.axis("off")
plt.tight_layout()

out_path2 = FIGURES_DIR / f"{CASE_ID}_all_tumor_classes_overlay.png"
plt.savefig(out_path2, dpi=200)
plt.show()

print("Saved:", out_path2)
