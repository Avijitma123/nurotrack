import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from nurotrack.paths import (
    DUPLICATE_HASH_REPORT,
    SPLIT_CSV,
    TUMOR_PHENOTYPE_REPORT,
    ensure_project_dirs,
)

ensure_project_dirs()

df_volume = pd.read_csv(TUMOR_PHENOTYPE_REPORT)
df_hash = pd.read_csv(DUPLICATE_HASH_REPORT)

df = df_volume.merge(df_hash, on="case_id", how="left")

# Very important:
# If labels are duplicate, keep those cases in the same split.
# If images are duplicate, also keep them in the same split.
# In your current result, only label duplicates exist.
df["split_group"] = df["case_id"]

df.loc[
    df["label_duplicate_group_size"] > 1,
    "split_group"
] = df["label_hash"]

df.loc[
    df["image_duplicate_group_size"] > 1,
    "split_group"
] = df["image_hash"]

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42
)

train_idx, val_idx = next(
    splitter.split(
        df,
        groups=df["split_group"]
    )
)

df["split"] = "train"
df.loc[val_idx, "split"] = "val"

df.to_csv(SPLIT_CSV, index=False)

print("Saved:", SPLIT_CSV)

print("\nSplit counts")
print(df["split"].value_counts())

print("\nPhenotype distribution by split")
print(pd.crosstab(df["phenotype"], df["split"]))

print("\nMean whole tumor volume by split")
print(df.groupby("split")["whole_tumor_cm3"].mean())

print("\nDuplicate group check")
bad_groups = []

for group_id, group_df in df.groupby("split_group"):
    if group_df["split"].nunique() > 1:
        bad_groups.append(group_id)

if len(bad_groups) == 0:
    print("No duplicate label/image group is split across train and validation.")
else:
    print("Warning: duplicate groups split across train/val:")
    print(bad_groups)

print("\nDuplicate-label cases and their splits")
dup_df = df[df["label_duplicate_group_size"] > 1][
    ["case_id", "split", "phenotype", "whole_tumor_cm3", "label_duplicate_group_size"]
].sort_values("whole_tumor_cm3")

print(dup_df)
