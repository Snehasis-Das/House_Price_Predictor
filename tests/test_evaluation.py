import torch
from torch.utils.data import DataLoader, TensorDataset

from src import LinearRegressor
from src import evaluate_model


def test_evaluation_returns_metrics():
    # Dummy data
    X = torch.randn(20, 3)
    y = torch.randn(20)

    dataset = TensorDataset(X, y)
    loader = DataLoader(dataset, batch_size=5)

    model = LinearRegressor(input_dim=3)

    metrics = evaluate_model(model, loader, device="cpu")

    assert "mse" in metrics
    assert "rmse" in metrics

    assert isinstance(metrics["mse"], float)
    assert isinstance(metrics["rmse"], float)

    assert metrics["mse"] >= 0
    assert metrics["rmse"] >= 0
