import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from nurotrack.paths import (
    FIGURES_DIR,
    TUMOR_PHENOTYPE_REPORT,
    TUMOR_VOLUME_REPORT,
    ensure_project_dirs,
)

ensure_project_dirs()

df = pd.read_csv(TUMOR_VOLUME_REPORT)

eps = 1e-6

df["edema_ratio"] = df["edema_cm3"] / (df["whole_tumor_cm3"] + eps)
df["core_ratio"] = df["non_enhancing_core_cm3"] / (df["whole_tumor_cm3"] + eps)
df["enhancing_ratio"] = df["enhancing_tumor_cm3"] / (df["whole_tumor_cm3"] + eps)

def classify_phenotype(row):
    whole = row["whole_tumor_cm3"]
    edema_r = row["edema_ratio"]
    core_r = row["core_ratio"]
    enh_r = row["enhancing_ratio"]

    if whole < 15:
        return "Small tumor"

    if enh_r < 0.02:
        return "Non-enhancing / minimal enhancing"

    if edema_r >= 0.65:
        return "Edema-dominant"

    if enh_r >= 0.40:
        return "Enhancing-dominant"

    if core_r >= 0.40:
        return "Core-dominant"

    if whole >= 200:
        return "Large tumor burden"

    return "Mixed phenotype"

df["phenotype"] = df.apply(classify_phenotype, axis=1)

df.to_csv(TUMOR_PHENOTYPE_REPORT, index=False)

print("\nPhenotype Counts")
print("----------------")
print(df["phenotype"].value_counts())

print("\nAverage volume by phenotype")
print("---------------------------")
print(df.groupby("phenotype")[[
    "whole_tumor_cm3",
    "edema_cm3",
    "non_enhancing_core_cm3",
    "enhancing_tumor_cm3"
]].mean().sort_values("whole_tumor_cm3", ascending=False))

print("\nCases with no or very low enhancing tumor")
print("----------------------------------------")
print(df[df["enhancing_ratio"] < 0.02][[
    "case_id",
    "whole_tumor_cm3",
    "edema_cm3",
    "non_enhancing_core_cm3",
    "enhancing_tumor_cm3",
    "enhancing_ratio"
]].head(20))

print("\nPossible duplicate volume signatures")
print("------------------------------------")

dup_cols = [
    "edema_cm3",
    "non_enhancing_core_cm3",
    "enhancing_tumor_cm3",
    "whole_tumor_cm3"
]

# Round to reduce tiny floating differences
df_dup = df.copy()
for col in dup_cols:
    df_dup[col + "_round"] = df_dup[col].round(2)

round_cols = [col + "_round" for col in dup_cols]

duplicates = df_dup[df_dup.duplicated(subset=round_cols, keep=False)]
duplicates = duplicates.sort_values(round_cols)

if len(duplicates) == 0:
    print("No duplicate volume signatures found after rounding.")
else:
    print(duplicates[["case_id"] + dup_cols + ["phenotype"]])

# Plot phenotype counts
plt.figure(figsize=(10, 6))
df["phenotype"].value_counts().plot(kind="bar")
plt.xlabel("Tumor Phenotype")
plt.ylabel("Number of Cases")
plt.title("Tumor Phenotype Distribution")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.savefig(FIGURES_DIR / "tumor_phenotype_distribution.png", dpi=200)
plt.show()

# Scatter: edema ratio vs enhancing ratio
plt.figure(figsize=(8, 6))
plt.scatter(df["edema_ratio"], df["enhancing_ratio"], alpha=0.7)
plt.xlabel("Edema Ratio")
plt.ylabel("Enhancing Tumor Ratio")
plt.title("Edema Ratio vs Enhancing Tumor Ratio")
plt.tight_layout()
plt.savefig(FIGURES_DIR / "edema_vs_enhancing_ratio.png", dpi=200)
plt.show()

# Scatter: whole tumor volume vs enhancing ratio
plt.figure(figsize=(8, 6))
plt.scatter(df["whole_tumor_cm3"], df["enhancing_ratio"], alpha=0.7)
plt.xlabel("Whole Tumor Volume (cm³)")
plt.ylabel("Enhancing Tumor Ratio")
plt.title("Whole Tumor Volume vs Enhancing Ratio")
plt.tight_layout()
plt.savefig(FIGURES_DIR / "volume_vs_enhancing_ratio.png", dpi=200)
plt.show()
