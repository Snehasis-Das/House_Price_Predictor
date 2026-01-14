import torch

from src import LinearRegressor


def test_linear_regressor_forward():
    batch_size = 8
    input_dim = 10

    model = LinearRegressor(input_dim=input_dim)

    X = torch.randn(batch_size, input_dim)
    y_hat = model(X)

    assert isinstance(y_hat, torch.Tensor)
    assert y_hat.shape == (batch_size,)
