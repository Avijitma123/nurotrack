from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "raw" / "Task01_BrainTumour"
IMAGES_TR_DIR = DATA_DIR / "imagesTr"
IMAGES_TS_DIR = DATA_DIR / "imagesTs"
LABELS_TR_DIR = DATA_DIR / "labelsTr"
DATASET_JSON = DATA_DIR / "dataset.json"

MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
TABLES_DIR = REPORTS_DIR / "tables"
FIGURES_DIR = REPORTS_DIR / "figures"
RUNS_DIR = PROJECT_ROOT / "runs"

SPLIT_CSV = TABLES_DIR / "train_val_split_leakage_safe.csv"
DUPLICATE_HASH_REPORT = TABLES_DIR / "duplicate_hash_report.csv"
TUMOR_VOLUME_REPORT = TABLES_DIR / "tumor_volume_report.csv"
TUMOR_PHENOTYPE_REPORT = TABLES_DIR / "tumor_phenotype_report.csv"


def ensure_project_dirs() -> None:
    """Create local output directories used by scripts."""
    for path in (MODELS_DIR, TABLES_DIR, FIGURES_DIR, RUNS_DIR):
        path.mkdir(parents=True, exist_ok=True)
