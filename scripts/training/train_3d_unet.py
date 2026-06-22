import os
import torch
import pandas as pd

from nurotrack.paths import (
    IMAGES_TR_DIR,
    LABELS_TR_DIR,
    RUNS_DIR,
    SPLIT_CSV,
    ensure_project_dirs,
)
from monai.data import Dataset, DataLoader, decollate_batch
from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    NormalizeIntensityd,
    RandCropByPosNegLabeld,
    RandFlipd,
    RandRotate90d,
    EnsureTyped,
    Lambdad,
    AsDiscrete,
)
from monai.networks.nets import UNet
from monai.losses import DiceCELoss
from monai.metrics import DiceMetric
from monai.inferers import sliding_window_inference
from monai.utils import set_determinism


# -----------------------------
# Paths
# -----------------------------
ensure_project_dirs()

OUTPUT_DIR = RUNS_DIR / "unet_3d"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

images_dir = IMAGES_TR_DIR
labels_dir = LABELS_TR_DIR


# -----------------------------
# Basic settings
# -----------------------------
set_determinism(seed=42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    torch.backends.cudnn.benchmark = True


# For RTX 4050 6 GB, start safely
ROI_SIZE = (64, 64, 64)

MAX_EPOCHS = 30
VAL_INTERVAL = 2

# Use DEBUG=True only to test code quickly
DEBUG = False


# -----------------------------
# Read leakage-safe split
# -----------------------------
split_df = pd.read_csv(SPLIT_CSV)

print("Total cases in split CSV:", len(split_df))
print(split_df["split"].value_counts())

train_df = split_df[split_df["split"] == "train"].reset_index(drop=True)
val_df = split_df[split_df["split"] == "val"].reset_index(drop=True)

if DEBUG:
    train_df = train_df.head(20)
    val_df = val_df.head(5)
    MAX_EPOCHS = 2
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


# -----------------------------
# Transforms
# -----------------------------
train_transforms = Compose([
    LoadImaged(keys=["image", "label"]),

    # Image shape: H, W, D, 4
    # Convert to: 4, H, W, D
    EnsureChannelFirstd(keys=["image"], channel_dim=-1),

    # Label shape: H, W, D
    # Convert to: 1, H, W, D
    EnsureChannelFirstd(keys=["label"], channel_dim="no_channel"),

    NormalizeIntensityd(
        keys=["image"],
        nonzero=True,
        channel_wise=True
    ),

    RandCropByPosNegLabeld(
        keys=["image", "label"],
        label_key="label",
        spatial_size=ROI_SIZE,
        pos=1,
        neg=1,
        num_samples=1,
        image_key="image",
        image_threshold=0,
    ),

    RandFlipd(keys=["image", "label"], spatial_axis=0, prob=0.5),
    RandFlipd(keys=["image", "label"], spatial_axis=1, prob=0.5),
    RandFlipd(keys=["image", "label"], spatial_axis=2, prob=0.5),

    RandRotate90d(keys=["image", "label"], prob=0.5, max_k=3),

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


# -----------------------------
# Dataset and DataLoader
# -----------------------------
train_ds = Dataset(data=train_files, transform=train_transforms)
val_ds = Dataset(data=val_files, transform=val_transforms)

train_loader = DataLoader(
    train_ds,
    batch_size=1,
    shuffle=True,
    num_workers=2,
    pin_memory=torch.cuda.is_available()
)

val_loader = DataLoader(
    val_ds,
    batch_size=1,
    shuffle=False,
    num_workers=2,
    pin_memory=torch.cuda.is_available()
)


# -----------------------------
# Model
# -----------------------------
model = UNet(
    spatial_dims=3,
    in_channels=4,
    out_channels=4,
    channels=(16, 32, 64, 128),
    strides=(2, 2, 2),
    num_res_units=2,
).to(device)

loss_function = DiceCELoss(
    to_onehot_y=True,
    softmax=True
)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=1e-4,
    weight_decay=1e-5
)

dice_metric = DiceMetric(
    include_background=False,
    reduction="mean"
)

post_pred = AsDiscrete(argmax=True, to_onehot=4)
post_label = AsDiscrete(to_onehot=4)

scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())


# -----------------------------
# Training loop
# -----------------------------
best_metric = -1.0
best_metric_epoch = -1

for epoch in range(MAX_EPOCHS):
    print("-" * 70)
    print(f"Epoch {epoch + 1}/{MAX_EPOCHS}")

    model.train()

    epoch_loss = 0.0
    step = 0

    for batch_data in train_loader:
        step += 1

        inputs = batch_data["image"].to(device)
        labels = batch_data["label"].to(device)

        optimizer.zero_grad(set_to_none=True)

        with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
            outputs = model(inputs)
            loss = loss_function(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        epoch_loss += loss.item()

        if step % 20 == 0:
            print(
                f"Step {step}/{len(train_loader)}, "
                f"train loss: {loss.item():.4f}"
            )

    epoch_loss /= max(step, 1)

    print(f"Epoch {epoch + 1} average loss: {epoch_loss:.4f}")

    # -----------------------------
    # Validation
    # -----------------------------
    if (epoch + 1) % VAL_INTERVAL == 0:
        model.eval()

        with torch.no_grad():
            for val_data in val_loader:
                val_inputs = val_data["image"].to(device)
                val_labels = val_data["label"].to(device)

                with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                    val_outputs = sliding_window_inference(
                        inputs=val_inputs,
                        roi_size=ROI_SIZE,
                        sw_batch_size=1,
                        predictor=model,
                        overlap=0.5,
                    )

                val_outputs = [
                    post_pred(i) for i in decollate_batch(val_outputs)
                ]

                val_labels = [
                    post_label(i) for i in decollate_batch(val_labels)
                ]

                dice_metric(y_pred=val_outputs, y=val_labels)

            metric = dice_metric.aggregate().item()
            dice_metric.reset()

        print(f"Validation mean Dice: {metric:.4f}")

        if metric > best_metric:
            best_metric = metric
            best_metric_epoch = epoch + 1

            best_model_path = OUTPUT_DIR / "best_3d_unet_leakage_safe.pth"

            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_metric": best_metric,
                "roi_size": ROI_SIZE,
            }, best_model_path)

            print("Saved new best model:", best_model_path)

        print(
            f"Current best Dice: {best_metric:.4f} "
            f"at epoch {best_metric_epoch}"
        )


print("Training completed.")
print(f"Best validation Dice: {best_metric:.4f} at epoch {best_metric_epoch}")
