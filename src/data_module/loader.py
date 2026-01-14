from torch.utils.data import DataLoader

from src.data_module.dataset import TensorDataset


def get_dataloader(
    data_path,
    batch_size: int,
    shuffle: bool = True,
):
    """
    Create a DataLoader from a prepared tensor dataset.

    Parameters
    ----------
    data_path : str or Path
        Path to train_vectors.pt or test_vectors.pt
    batch_size : int
        Batch size
    shuffle : bool
        Whether to shuffle data

    Returns
    -------
    DataLoader
    """
    dataset = TensorDataset(data_path)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=False,
    )
