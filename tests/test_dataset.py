import torch

from src import TensorDataset
from src.config import TRAIN_VECTORS_PATH


def test_tensor_dataset_basic():
    dataset = TensorDataset(TRAIN_VECTORS_PATH)

    # Dataset length
    assert len(dataset) > 0

    # Single sample
    X, y = dataset[0]

    assert isinstance(X, torch.Tensor)
    assert isinstance(y, torch.Tensor)

    # Shape expectations
    assert X.ndim == 1
    assert y.ndim == 0  # scalar target
