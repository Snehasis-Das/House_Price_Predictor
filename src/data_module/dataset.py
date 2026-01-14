import torch
from torch.utils.data import Dataset
from pathlib import Path


class TensorDataset(Dataset):
    """
    Dataset wrapper for prepared tensor data saved as .pt files.
    """

    def __init__(self, data_path):
        data_path = Path(data_path)

        if not data_path.exists():
            raise FileNotFoundError(f"Data file not found: {data_path}")

        data = torch.load(data_path)

        self.X = data["X"]
        self.y = data["y"]

        if self.X.shape[0] != self.y.shape[0]:
            raise ValueError("Feature and target size mismatch")

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]
