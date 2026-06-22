import argparse
import csv
import os

import numpy as np
import pandas as pd
import torch
import torch.multiprocessing as mp
from scipy.ndimage import label as connected_component_label

from nurotrack.paths import (
    DATA_DIR,
    IMAGES_TR_DIR,
    LABELS_TR_DIR,
    MODELS_DIR,
    TABLES_DIR,
    SPLIT_CSV,
    ensure_project_dirs,
)
from monai.data import Dataset, DataLoader, decollate_batch
from monai.inferers import sliding_window_inference
from monai.metrics import DiceMetric
from monai.networks.nets import SegResNet
from monai.transforms import (
    AsDiscrete,
    Compose,
    EnsureChannelFirstd,
    EnsureTyped,
    Lambdad,
    LoadImaged,
    NormalizeIntensityd,
)
from monai.utils import set_determinism


try:
    mp.set_sharing_strategy("file_system")
except RuntimeError:
    pass


ensure_project_dirs()

DEFAULT_CHECKPOINT = MODELS_DIR / "best_segresnet_a100.pth"
DEFAULT_OUTPUT_CSV = TABLES_DIR / "test_metrics_segresnet_a100.csv"

IMAGES_DIR = IMAGES_TR_DIR
LABELS_DIR = LABELS_TR_DIR

NUM_CLASSES = 4
SW_BATCH_SIZE = 4
VAL_NUM_WORKERS = 1
PIN_MEMORY = False
PERSISTENT_WORKERS = False

MIN_COMPONENT_SIZE_BY_CLASS = {
    1: 100,
    2: 30,
    3: 30,
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate the trained SegResNet checkpoint on the leakage-safe validation split."
    )
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--split", default="val", choices=["train", "val"])
    parser.add_argument("--output-csv", default=DEFAULT_OUTPUT_CSV)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


def validate_paths(checkpoint):
    required_paths = [DATA_DIR, IMAGES_DIR, LABELS_DIR, SPLIT_CSV, checkpoint]
    for path in required_paths:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Required path not found: {path}")


def make_data_list(split_name, limit=None):
    split_df = pd.read_csv(SPLIT_CSV)
    test_df = split_df[split_df["split"] == split_name].reset_index(drop=True)

    if limit is not None:
        test_df = test_df.head(limit)

    data_list = []
    for _, row in test_df.iterrows():
        case_id = row["case_id"]
        image_path = os.path.join(IMAGES_DIR, case_id + ".nii.gz")
        label_path = os.path.join(LABELS_DIR, case_id + ".nii.gz")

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


def remove_small_components(seg_np, min_size_by_class):
    cleaned = seg_np.copy()

    for class_id, min_size in min_size_by_class.items():
        class_mask = cleaned == class_id

        if class_mask.sum() == 0:
            continue

        labeled_mask, num_components = connected_component_label(class_mask)

        for component_id in range(1, num_components + 1):
            component = labeled_mask == component_id
            if int(component.sum()) < min_size:
                cleaned[component] = 0

    return cleaned


def logits_to_onehot_with_postprocess(logits, min_size_by_class):
    probs = torch.softmax(logits, dim=0)
    seg = torch.argmax(probs, dim=0)
    seg_np = seg.detach().cpu().numpy().astype(np.uint8)

    cleaned_np = remove_small_components(seg_np, min_size_by_class)
    cleaned_tensor = torch.as_tensor(cleaned_np, dtype=torch.long)

    onehot = torch.nn.functional.one_hot(
        cleaned_tensor,
        num_classes=NUM_CLASSES,
    )

    return onehot.permute(3, 0, 1, 2).float()


def build_model(ckpt, device):
    model = SegResNet(
        spatial_dims=3,
        in_channels=4,
        out_channels=NUM_CLASSES,
        init_filters=ckpt.get("init_filters", 32),
        blocks_down=tuple(ckpt.get("blocks_down", (1, 2, 2, 4))),
        blocks_up=tuple(ckpt.get("blocks_up", (1, 1, 1))),
        dropout_prob=ckpt.get("dropout_prob", 0.2),
    ).to(device)

    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


def main():
    args = parse_args()
    validate_paths(args.checkpoint)
    set_determinism(seed=42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    )
    print("Device:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

    test_files = make_data_list(args.split, args.limit)
    print(f"{args.split.capitalize()} cases:", len(test_files))

    test_transforms = Compose([
        LoadImaged(keys=["image", "label"]),
        EnsureChannelFirstd(keys=["image"], channel_dim=-1),
        EnsureChannelFirstd(keys=["label"], channel_dim="no_channel"),
        NormalizeIntensityd(keys=["image"], nonzero=True, channel_wise=True),
        EnsureTyped(keys=["image", "label"]),
        Lambdad(keys=["label"], func=lambda x: x.long()),
    ])

    test_ds = Dataset(data=test_files, transform=test_transforms)
    test_loader = DataLoader(
        test_ds,
        batch_size=1,
        shuffle=False,
        num_workers=VAL_NUM_WORKERS,
        pin_memory=PIN_MEMORY,
        persistent_workers=PERSISTENT_WORKERS,
    )

    ckpt = torch.load(args.checkpoint, map_location=device)
    if not isinstance(ckpt, dict) or "model_state_dict" not in ckpt:
        raise ValueError(
            f"{args.checkpoint} must be a SegResNet checkpoint with model_state_dict."
        )

    roi_size = tuple(ckpt.get("roi_size", (128, 128, 128)))
    min_component_size = ckpt.get(
        "postprocessing",
        MIN_COMPONENT_SIZE_BY_CLASS,
    )

    print("Checkpoint:", args.checkpoint)
    print("Checkpoint epoch:", ckpt.get("epoch", "unknown"))
    print("Best validation metric:", ckpt.get("best_metric", "unknown"))
    print("ROI size:", roi_size)
    print("Post-processing:", min_component_size)

    model = build_model(ckpt, device)

    dice_metric_raw_mean = DiceMetric(include_background=False, reduction="mean")
    dice_metric_post_mean = DiceMetric(include_background=False, reduction="mean")
    dice_metric_post_batch = DiceMetric(include_background=False, reduction="mean_batch")

    post_pred_raw = AsDiscrete(argmax=True, to_onehot=NUM_CLASSES)
    post_label = AsDiscrete(to_onehot=NUM_CLASSES)

    rows = []

    with torch.no_grad():
        for index, test_data in enumerate(test_loader, start=1):
            test_inputs = test_data["image"].to(device)
            test_labels = test_data["label"].to(device)
            case_id = test_data["case_id"][0]

            print(f"[{index}/{len(test_loader)}] Testing {case_id}")

            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                test_outputs = sliding_window_inference(
                    inputs=test_inputs,
                    roi_size=roi_size,
                    sw_batch_size=SW_BATCH_SIZE if device.type == "cuda" else 1,
                    predictor=model,
                    overlap=0.5,
                    mode="gaussian",
                )

            raw_outputs = [
                post_pred_raw(i).cpu()
                for i in decollate_batch(test_outputs)
            ]
            post_outputs = [
                logits_to_onehot_with_postprocess(i, min_component_size)
                for i in decollate_batch(test_outputs)
            ]
            labels_onehot = [
                post_label(i).cpu()
                for i in decollate_batch(test_labels)
            ]

            case_raw_metric = DiceMetric(include_background=False, reduction="mean")
            case_post_metric = DiceMetric(include_background=False, reduction="mean")
            case_post_batch_metric = DiceMetric(
                include_background=False,
                reduction="mean_batch",
            )

            case_raw_metric(y_pred=raw_outputs, y=labels_onehot)
            case_post_metric(y_pred=post_outputs, y=labels_onehot)
            case_post_batch_metric(y_pred=post_outputs, y=labels_onehot)

            raw_dice = case_raw_metric.aggregate().item()
            post_dice = case_post_metric.aggregate().item()
            per_class_post = case_post_batch_metric.aggregate()

            dice_metric_raw_mean(y_pred=raw_outputs, y=labels_onehot)
            dice_metric_post_mean(y_pred=post_outputs, y=labels_onehot)
            dice_metric_post_batch(y_pred=post_outputs, y=labels_onehot)

            rows.append({
                "case_id": case_id,
                "raw_mean_dice": raw_dice,
                "post_mean_dice": post_dice,
                "post_edema_dice": per_class_post[0].item(),
                "post_non_enhancing_core_dice": per_class_post[1].item(),
                "post_enhancing_tumor_dice": per_class_post[2].item(),
            })

    raw_mean_dice = dice_metric_raw_mean.aggregate().item()
    post_mean_dice = dice_metric_post_mean.aggregate().item()
    per_class_post_dice = dice_metric_post_batch.aggregate()

    post_edema_dice = per_class_post_dice[0].item()
    post_core_dice = per_class_post_dice[1].item()
    post_enhancing_dice = per_class_post_dice[2].item()

    print("-" * 80)
    print(f"Test RAW mean Dice: {raw_mean_dice:.4f}")
    print(f"Test POST mean Dice: {post_mean_dice:.4f}")
    print(f"Post Edema Dice: {post_edema_dice:.4f}")
    print(f"Post Non-enhancing/Core Dice: {post_core_dice:.4f}")
    print(f"Post Enhancing Tumor Dice: {post_enhancing_dice:.4f}")

    os.makedirs(os.path.dirname(str(args.output_csv)), exist_ok=True)
    with open(args.output_csv, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "case_id",
                "raw_mean_dice",
                "post_mean_dice",
                "post_edema_dice",
                "post_non_enhancing_core_dice",
                "post_enhancing_tumor_dice",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    print("Saved per-case metrics:", args.output_csv)


if __name__ == "__main__":
    main()
