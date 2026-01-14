import torch

from src import get_dataloader
from src.config import TRAIN_VECTORS_PATH


def test_dataloader_outputs_batches():
    loader = get_dataloader(
        TRAIN_VECTORS_PATH,
        batch_size=4,
        shuffle=False,
    )

    batch_X, batch_y = next(iter(loader))

    assert isinstance(batch_X, torch.Tensor)
    assert isinstance(batch_y, torch.Tensor)

    assert batch_X.ndim == 2
    assert batch_y.ndim == 1

    assert batch_X.shape[0] == batch_y.shape[0]
