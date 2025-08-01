from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MNIST_DIR = PROJECT_ROOT / "datasets" / "mnist"
FASHION_DIR = PROJECT_ROOT / "datasets" / "fashion_correct"
COMBINED_DATA_DIR = PROJECT_ROOT / "datasets" / "combined"
FIGURES_DIR = PROJECT_ROOT / "figures"
CSV_DIR = PROJECT_ROOT / "csv_data"
TRAIN_LOSS_DIR = PROJECT_ROOT / "train_loss_csv"
VALID_LOSS_DIR = PROJECT_ROOT / "valid_loss_csv"
