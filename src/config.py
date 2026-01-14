from pathlib import Path

# =========================
# Base directories
# =========================


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"

RAW_DATA_PATH = DATA_DIR / "raw" / "House_Price_India.csv"

# =========================
# Prepared data artifacts
# =========================

TRAIN_VECTORS_PATH = DATA_DIR / "train_vectors.pt"
TEST_VECTORS_PATH = DATA_DIR / "test_vectors.pt"

ARTIFACTS_DIR = DATA_DIR / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "model.pt"
SCALER_PATH = ARTIFACTS_DIR / "scaler.pkl"
TARGET_SCALER_PATH = ARTIFACTS_DIR / "target_scaler.pkl"

# =========================
# Data split & reproducibility
# =========================

TEST_SIZE = 0.2
RANDOM_SEED = 42
BATCH_SIZE = 32