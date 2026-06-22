import os
import csv
import numpy as np
import torch
import torch.multiprocessing as mp
import pandas as pd

from nurotrack.paths import (
    DATA_DIR,
    IMAGES_TR_DIR,
    LABELS_TR_DIR,
    RUNS_DIR,
    SPLIT_CSV,
    ensure_project_dirs,
)
from scipy.ndimage import label as connected_component_label

from monai.data import Dataset, DataLoader, decollate_batch
from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    NormalizeIntensityd,
    RandCropByPosNegLabeld,
    RandFlipd,
    RandRotate90d,
    RandScaleIntensityd,
    RandShiftIntensityd,
    RandGaussianNoised,
    EnsureTyped,
    Lambdad,
    AsDiscrete,
)
from monai.networks.nets import SegResNet
from monai.losses import DiceCELoss
from monai.metrics import DiceMetric
from monai.inferers import sliding_window_inference
from monai.utils import set_determinism


# -------------------------------------------------------
# Multiprocessing fix for large 3D MRI DataLoader
# -------------------------------------------------------
try:
    mp.set_sharing_strategy("file_system")
except RuntimeError:
    pass


# -------------------------------------------------------
# Paths
# -------------------------------------------------------
ensure_project_dirs()

OUTPUT_DIR = RUNS_DIR / "segresnet_a100"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

images_dir = IMAGES_TR_DIR
labels_dir = LABELS_TR_DIR

LOG_CSV = OUTPUT_DIR / "training_log_segresnet_a100.csv"


# -------------------------------------------------------
# Reproducibility and device
# -------------------------------------------------------
set_determinism(seed=42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

if not torch.cuda.is_available():
    raise RuntimeError(
        "CUDA is not available. Stop training. Check PyTorch CUDA installation."
    )

print("GPU:", torch.cuda.get_device_name(0))

torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision("high")


# -------------------------------------------------------
# A100 best-accuracy settings
# -------------------------------------------------------
ROI_SIZE = (128, 128, 128)

MAX_EPOCHS = 300
VAL_INTERVAL = 5

TRAIN_BATCH_SIZE = 1
VAL_BATCH_SIZE = 1

# Each training case generates 4 random 3D patches
NUM_SAMPLES = 4

# Sliding-window inference batch size for A100
SW_BATCH_SIZE = 4

LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-5

DEBUG = False


# -------------------------------------------------------
# Stable DataLoader settings
# -------------------------------------------------------
# Keep these stable because pin_memory caused crash earlier.
TRAIN_NUM_WORKERS = 2
VAL_NUM_WORKERS = 1
PIN_MEMORY = False
PERSISTENT_WORKERS = False


# -------------------------------------------------------
# Post-processing settings
# -------------------------------------------------------
# Voxel spacing in MSD BrainTumour is usually 1mm³, so:
# 30 voxels = 0.03 cm³
# 100 voxels = 0.10 cm³
#
# Keep thresholds conservative so we do not remove real small tumors.
MIN_COMPONENT_SIZE_BY_CLASS = {
    1: 100,   # edema
    2: 30,    # non-enhancing/core
    3: 30,    # enhancing tumor
}

NUM_CLASSES = 4


# -------------------------------------------------------
# Validate paths
# -------------------------------------------------------
if not os.path.exists(DATA_DIR):
    raise FileNotFoundError(f"DATA_DIR not found: {DATA_DIR}")

if not os.path.exists(images_dir):
    raise FileNotFoundError(f"imagesTr not found: {images_dir}")

if not os.path.exists(labels_dir):
    raise FileNotFoundError(f"labelsTr not found: {labels_dir}")

if not os.path.exists(SPLIT_CSV):
    raise FileNotFoundError(f"SPLIT_CSV not found: {SPLIT_CSV}")


# -------------------------------------------------------
# Read leakage-safe split
# -------------------------------------------------------
split_df = pd.read_csv(SPLIT_CSV)

print("Total cases in split CSV:", len(split_df))
print(split_df["split"].value_counts())

train_df = split_df[split_df["split"] == "train"].reset_index(drop=True)
val_df = split_df[split_df["split"] == "val"].reset_index(drop=True)

if DEBUG:
    train_df = train_df.head(20)
    val_df = val_df.head(5)
    MAX_EPOCHS = 2
    VAL_INTERVAL = 1
    print("DEBUG MODE ENABLED")


def make_data_list(df):
    data_list = []

    for _, row in df.iterrows():
        case_id = row["case_id"]

        image_path = os.path.join(images_dir, case_id + ".nii.gz")
        label_path = os.path.join(labels_dir, case_id + ".nii.gz")

        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")

        if not os.path.exists(label_path):
            raise FileNotFoundError(f"Label not found: {label_path}")

        data_list.append({
            "image": image_path,
            "label": label_path,
            "case_id": case_id,
            "phenotype": row["phenotype"],
            "whole_tumor_cm3": row["whole_tumor_cm3"],
        })

    return data_list


train_files = make_data_list(train_df)
val_files = make_data_list(val_df)

print("Training cases:", len(train_files))
print("Validation cases:", len(val_files))


# -------------------------------------------------------
# Transforms
# -------------------------------------------------------
train_transforms = Compose([
    LoadImaged(keys=["image", "label"]),

    # Image shape: H, W, D, 4 -> 4, H, W, D
    EnsureChannelFirstd(keys=["image"], channel_dim=-1),

    # Label shape: H, W, D -> 1, H, W, D
    EnsureChannelFirstd(keys=["label"], channel_dim="no_channel"),

    NormalizeIntensityd(
        keys=["image"],
        nonzero=True,
        channel_wise=True
    ),

    # Better tumor-focused sampling:
    # pos=3, neg=1 means more tumor-centered crops.
    RandCropByPosNegLabeld(
        keys=["image", "label"],
        label_key="label",
        spatial_size=ROI_SIZE,
        pos=3,
        neg=1,
        num_samples=NUM_SAMPLES,
        image_key="image",
        image_threshold=0,
    ),

    RandFlipd(keys=["image", "label"], spatial_axis=0, prob=0.5),
    RandFlipd(keys=["image", "label"], spatial_axis=1, prob=0.5),
    RandFlipd(keys=["image", "label"], spatial_axis=2, prob=0.5),

    RandRotate90d(keys=["image", "label"], prob=0.5, max_k=3),

    # MRI intensity augmentation
    RandScaleIntensityd(keys=["image"], factors=0.1, prob=0.5),
    RandShiftIntensityd(keys=["image"], offsets=0.1, prob=0.5),
    RandGaussianNoised(keys=["image"], prob=0.15, mean=0.0, std=0.01),

    EnsureTyped(keys=["image", "label"]),
    Lambdad(keys=["label"], func=lambda x: x.long()),
])


val_transforms = Compose([
    LoadImaged(keys=["image", "label"]),

    EnsureChannelFirstd(keys=["image"], channel_dim=-1),
    EnsureChannelFirstd(keys=["label"], channel_dim="no_channel"),

    NormalizeIntensityd(
        keys=["image"],
        nonzero=True,
        channel_wise=True
    ),

    EnsureTyped(keys=["image", "label"]),
    Lambdad(keys=["label"], func=lambda x: x.long()),
])


# -------------------------------------------------------
# Dataset and DataLoader
# -------------------------------------------------------
train_ds = Dataset(data=train_files, transform=train_transforms)
val_ds = Dataset(data=val_files, transform=val_transforms)

train_loader = DataLoader(
    train_ds,
    batch_size=TRAIN_BATCH_SIZE,
    shuffle=True,
    num_workers=TRAIN_NUM_WORKERS,
    pin_memory=PIN_MEMORY,
    persistent_workers=PERSISTENT_WORKERS,
)

val_loader = DataLoader(
    val_ds,
    batch_size=VAL_BATCH_SIZE,
    shuffle=False,
    num_workers=VAL_NUM_WORKERS,
    pin_memory=PIN_MEMORY,
    persistent_workers=PERSISTENT_WORKERS,
)


# -------------------------------------------------------
# Post-processing helper
# -------------------------------------------------------
def remove_small_components(seg_np, min_size_by_class):
    """
    Remove tiny disconnected false-positive islands from predicted segmentation.

    seg_np shape: H, W, D
    values: 0, 1, 2, 3
    """
    cleaned = seg_np.copy()

    for class_id, min_size in min_size_by_class.items():
        class_mask = cleaned == class_id

        if class_mask.sum() == 0:
            continue

        labeled_mask, num_components = connected_component_label(class_mask)

        for component_id in range(1, num_components + 1):
            component = labeled_mask == component_id
            component_size = int(component.sum())

            if component_size < min_size:
                cleaned[component] = 0

    return cleaned


def logits_to_onehot_with_postprocess(logits):
    """
    Convert model logits to cleaned one-hot prediction.

    logits shape: C, H, W, D
    output shape: C, H, W, D
    """
    probs = torch.softmax(logits, dim=0)
    seg = torch.argmax(probs, dim=0)

    seg_np = seg.detach().cpu().numpy().astype(np.uint8)

    cleaned_np = remove_small_components(
        seg_np,
        MIN_COMPONENT_SIZE_BY_CLASS
    )

    cleaned_tensor = torch.as_tensor(cleaned_np, dtype=torch.long)

    onehot = torch.nn.functional.one_hot(
        cleaned_tensor,
        num_classes=NUM_CLASSES
    )

    # H, W, D, C -> C, H, W, D
    onehot = onehot.permute(3, 0, 1, 2).float()

    return onehot


# -------------------------------------------------------
# Model: SegResNet
# -------------------------------------------------------
model = SegResNet(
    spatial_dims=3,
    in_channels=4,
    out_channels=4,
    init_filters=32,
    blocks_down=(1, 2, 2, 4),
    blocks_up=(1, 1, 1),
    dropout_prob=0.2,
).to(device)


# -------------------------------------------------------
# Loss: DiceCE without background
# -------------------------------------------------------
loss_function = DiceCELoss(
    to_onehot_y=True,
    softmax=True,
    include_background=False,
    lambda_dice=1.0,
    lambda_ce=1.0,
)


optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY,
)


scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=MAX_EPOCHS,
    eta_min=1e-6,
)


# Mean Dice, excluding background
dice_metric_raw_mean = DiceMetric(
    include_background=False,
    reduction="mean"
)

dice_metric_post_mean = DiceMetric(
    include_background=False,
    reduction="mean"
)

# Per-class post-processed Dice:
# class 1 edema, class 2 non-enhancing/core, class 3 enhancing
dice_metric_post_batch = DiceMetric(
    include_background=False,
    reduction="mean_batch"
)

post_pred_raw = AsDiscrete(argmax=True, to_onehot=NUM_CLASSES)
post_label = AsDiscrete(to_onehot=NUM_CLASSES)

scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())


# -------------------------------------------------------
# Create CSV log
# -------------------------------------------------------
if not os.path.exists(LOG_CSV):
    with open(LOG_CSV, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "epoch",
            "train_loss",
            "val_raw_mean_dice",
            "val_post_mean_dice",
            "post_edema_dice",
            "post_non_enhancing_core_dice",
            "post_enhancing_tumor_dice",
            "learning_rate",
        ])


# -------------------------------------------------------
# Training loop
# -------------------------------------------------------
best_metric = -1.0
best_metric_epoch = -1

best_model_path = OUTPUT_DIR / "best_segresnet_a100.pth"
latest_model_path = OUTPUT_DIR / "latest_segresnet_a100.pth"

for epoch in range(MAX_EPOCHS):
    print("-" * 80)
    print(f"Epoch {epoch + 1}/{MAX_EPOCHS}")

    model.train()

    epoch_loss = 0.0
    step = 0

    for batch_data in train_loader:
        step += 1

        inputs = batch_data["image"].to(device)
        labels = batch_data["label"].to(device)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
            outputs = model(inputs)
            loss = loss_function(outputs, labels)

        scaler.scale(loss).backward()

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=12.0)

        scaler.step(optimizer)
        scaler.update()

        epoch_loss += loss.item()

        if step % 20 == 0:
            print(
                f"Step {step}/{len(train_loader)}, "
                f"train loss: {loss.item():.4f}"
            )

    epoch_loss /= max(step, 1)
    scheduler.step()

    current_lr = optimizer.param_groups[0]["lr"]

    print(f"Epoch {epoch + 1} average loss: {epoch_loss:.4f}")
    print(f"Learning rate: {current_lr:.8f}")

    val_raw_mean_dice = None
    val_post_mean_dice = None
    post_edema_dice = None
    post_core_dice = None
    post_enhancing_dice = None

    # -------------------------------------------------------
    # Validation
    # -------------------------------------------------------
    if (epoch + 1) % VAL_INTERVAL == 0:
        model.eval()

        with torch.no_grad():
            for val_data in val_loader:
                val_inputs = val_data["image"].to(device)
                val_labels = val_data["label"].to(device)

                with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                    val_outputs = sliding_window_inference(
                        inputs=val_inputs,
                        roi_size=ROI_SIZE,
                        sw_batch_size=SW_BATCH_SIZE,
                        predictor=model,
                        overlap=0.5,
                        mode="gaussian",
                    )

                # Raw prediction Dice
                raw_outputs = [
                    post_pred_raw(i) for i in decollate_batch(val_outputs)
                ]

                # Post-processed prediction Dice
                post_outputs = [
                    logits_to_onehot_with_postprocess(i)
                    for i in decollate_batch(val_outputs)
                ]

                labels_onehot = [
                    post_label(i).cpu()
                    for i in decollate_batch(val_labels)
                ]

                raw_outputs = [i.cpu() for i in raw_outputs]
                post_outputs = [i.cpu() for i in post_outputs]

                dice_metric_raw_mean(y_pred=raw_outputs, y=labels_onehot)
                dice_metric_post_mean(y_pred=post_outputs, y=labels_onehot)
                dice_metric_post_batch(y_pred=post_outputs, y=labels_onehot)

            val_raw_mean_dice = dice_metric_raw_mean.aggregate().item()
            val_post_mean_dice = dice_metric_post_mean.aggregate().item()

            per_class_post_dice = dice_metric_post_batch.aggregate()

            dice_metric_raw_mean.reset()
            dice_metric_post_mean.reset()
            dice_metric_post_batch.reset()

        post_edema_dice = per_class_post_dice[0].item()
        post_core_dice = per_class_post_dice[1].item()
        post_enhancing_dice = per_class_post_dice[2].item()

        print(f"Validation RAW mean Dice: {val_raw_mean_dice:.4f}")
        print(f"Validation POST mean Dice: {val_post_mean_dice:.4f}")
        print(f"Post Edema Dice: {post_edema_dice:.4f}")
        print(f"Post Non-enhancing/Core Dice: {post_core_dice:.4f}")
        print(f"Post Enhancing Tumor Dice: {post_enhancing_dice:.4f}")

        # Save best model according to post-processed mean Dice
        if val_post_mean_dice > best_metric:
            best_metric = val_post_mean_dice
            best_metric_epoch = epoch + 1

            torch.save({
                "epoch": epoch + 1,
                "model_name": "SegResNet",
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_metric": best_metric,
                "roi_size": ROI_SIZE,
                "num_samples": NUM_SAMPLES,
                "learning_rate": LEARNING_RATE,
                "loss": "DiceCELoss(include_background=False)",
                "postprocessing": MIN_COMPONENT_SIZE_BY_CLASS,
                "init_filters": 32,
                "blocks_down": (1, 2, 2, 4),
                "blocks_up": (1, 1, 1),
                "dropout_prob": 0.2,
            }, best_model_path)

            print("Saved new best model:", best_model_path)

        torch.save({
            "epoch": epoch + 1,
            "model_name": "SegResNet",
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_metric": best_metric,
            "roi_size": ROI_SIZE,
            "num_samples": NUM_SAMPLES,
            "learning_rate": LEARNING_RATE,
            "loss": "DiceCELoss(include_background=False)",
            "postprocessing": MIN_COMPONENT_SIZE_BY_CLASS,
            "init_filters": 32,
            "blocks_down": (1, 2, 2, 4),
            "blocks_up": (1, 1, 1),
            "dropout_prob": 0.2,
        }, latest_model_path)

        print(
            f"Current best POST Dice: {best_metric:.4f} "
            f"at epoch {best_metric_epoch}"
        )

    # -------------------------------------------------------
    # Write log row
    # -------------------------------------------------------
    with open(LOG_CSV, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            epoch + 1,
            epoch_loss,
            val_raw_mean_dice,
            val_post_mean_dice,
            post_edema_dice,
            post_core_dice,
            post_enhancing_dice,
            current_lr,
        ])


print("Training completed.")
print(f"Best POST validation Dice: {best_metric:.4f} at epoch {best_metric_epoch}")
print("Best model:", best_model_path)
print("Latest model:", latest_model_path)
print("Training log:", LOG_CSV)
