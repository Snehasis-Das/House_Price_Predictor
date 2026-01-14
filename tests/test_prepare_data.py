import torch

from src import prepare_data
from src.config import (
    TRAIN_VECTORS_PATH,
    TEST_VECTORS_PATH,
    SCALER_PATH,
)


def test_prepare_data_creates_artifacts():
    """
    prepare_data should:
    - create train_vectors.pt
    - create test_vectors.pt
    - create scaler.pkl
    """

    # --------------------------------------------------
    # Cleanup (idempotent test)
    # --------------------------------------------------
    if TRAIN_VECTORS_PATH.exists():
        TRAIN_VECTORS_PATH.unlink()

    if TEST_VECTORS_PATH.exists():
        TEST_VECTORS_PATH.unlink()

    if SCALER_PATH.exists():
        SCALER_PATH.unlink()

    # --------------------------------------------------
    # Run preparation
    # --------------------------------------------------
    prepare_data()

    # --------------------------------------------------
    # Files must exist
    # --------------------------------------------------
    assert TRAIN_VECTORS_PATH.exists()
    assert TEST_VECTORS_PATH.exists()
    assert SCALER_PATH.exists()

    # --------------------------------------------------
    # Validate train data
    # --------------------------------------------------
    train_data = torch.load(TRAIN_VECTORS_PATH)
    test_data = torch.load(TEST_VECTORS_PATH)

    assert "X" in train_data and "y" in train_data
    assert "X" in test_data and "y" in test_data

    X_train, y_train = train_data["X"], train_data["y"]
    X_test, y_test = test_data["X"], test_data["y"]

    # --------------------------------------------------
    # Shape consistency
    # --------------------------------------------------
    assert X_train.ndim == 2
    assert X_test.ndim == 2
    assert y_train.ndim == 1
    assert y_test.ndim == 1

    assert X_train.shape[0] == y_train.shape[0]
    assert X_test.shape[0] == y_test.shape[0]

    # --------------------------------------------------
    # Train/test must have same feature dimension
    # --------------------------------------------------
    assert X_train.shape[1] == X_test.shape[1]
