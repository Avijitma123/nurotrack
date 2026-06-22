# NuroTrack

NuroTrack is a medical-imaging project for brain tumor segmentation experiments on the MSD/BraTS `Task01_BrainTumour` dataset. The repository contains training, evaluation, visualization, and dataset-analysis scripts for 3D MRI tumor segmentation with MONAI and PyTorch.

## Repository Layout

```text
nurotrack/                 Shared project paths and utilities
scripts/
  analysis/                Dataset statistics, duplicate checks, split creation
  training/                3D U-Net, SegResNet training, and checkpoint evaluation
  visualization/           MRI and tumor-mask visualization helpers
data/raw/                  Local dataset location, ignored by git
models/                    Local checkpoints, ignored by git
reports/
  tables/                  Generated CSV reports, ignored by git
  figures/                 Generated plots and visualizations, ignored by git
.github/                   GitHub workflow and templates
```

## Setup

Create a Python environment, then install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For CUDA training, install the PyTorch build that matches your CUDA version before running the training scripts.

## Data

Place the dataset here:

```text
data/raw/Task01_BrainTumour/
  dataset.json
  imagesTr/
  imagesTs/
  labelsTr/
```

The raw dataset is intentionally ignored by git because it is large and should not be committed to GitHub.

## Common Commands

Run dataset volume analysis:

```bash
python scripts/analysis/volume_analysis_all.py
python scripts/analysis/tumor_phenotype_analysis.py
python scripts/analysis/duplicate_hash_analysis.py
python scripts/analysis/create_leakage_safe_split.py
```

Train models:

```bash
python scripts/training/train_3d_unet.py
python scripts/training/train_SegResNet.py
```

Evaluate a SegResNet checkpoint:

```bash
python scripts/training/test_model.py --checkpoint models/best_segresnet_a100.pth
```

Generate sample visualizations:

```bash
python scripts/visualization/visualize_sample.py
python scripts/visualization/visualize_each_class.py
```

## GitHub Notes

- `data/raw/`, `models/*.pth`, training runs, generated tables, and generated figures are ignored.
- Keep small source files, documentation, and workflow files in git.
- Add a `LICENSE` file before publishing publicly if you want others to reuse the code under a specific license.
