import torch
from torch import nn


class LinearRegressor(nn.Module):
    """
    Simple linear regression model.

    y_hat = w · x + b
    """

    def __init__(self, input_dim: int):
        super().__init__()
        self.linear = nn.Linear(input_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Parameters
        ----------
        x : torch.Tensor
            Shape (batch_size, input_dim)

        Returns
        -------
        torch.Tensor
            Shape (batch_size,)
        """
        return self.linear(x).squeeze(1)
