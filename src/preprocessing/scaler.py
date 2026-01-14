import torch
import pickle
from pathlib import Path


class StandardScaler:
    """
    Standardizes features using Z-score normalization.

    x_scaled = (x - mean) / std
    """

    def __init__(self):
        self.mean = None
        self.std = None

    def fit(self, X: torch.Tensor):
        """
        Compute mean and std from training data.

        Parameters
        ----------
        X : torch.Tensor
            Shape (N, num_features)
        """
        if X.dim() != 2:
            raise ValueError("Input must be a 2D tensor")

        self.mean = X.mean(dim=0)
        self.std = X.std(dim=0)

        # Prevent division by zero
        self.std[self.std == 0] = 1.0

    def transform(self, X: torch.Tensor) -> torch.Tensor:
        """
        Apply standardization using stored mean and std.
        """
        if self.mean is None or self.std is None:
            raise RuntimeError("Scaler has not been fitted")

        return (X - self.mean) / self.std

    def fit_transform(self, X: torch.Tensor) -> torch.Tensor:
        """
        Fit on X, then transform X.
        """
        self.fit(X)
        return self.transform(X)

    def save(self, path):
        """
        Save scaler statistics to disk.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with open(path, "wb") as f:
            pickle.dump(
                {"mean": self.mean, "std": self.std},
                f
            )
    
    def inverse_transform(self, X: torch.Tensor) -> torch.Tensor:
        """
        Reverse standardization.

        x = x_scaled * std + mean
        """
        if self.mean is None or self.std is None:
            raise RuntimeError("Scaler has not been fitted")

        return X * self.std + self.mean

    @classmethod
    def load(cls, path):
        """
        Load scaler statistics from disk.
        """
        path = Path(path)

        with open(path, "rb") as f:
            data = pickle.load(f)

        scaler = cls()
        scaler.mean = data["mean"]
        scaler.std = data["std"]
        return scaler
