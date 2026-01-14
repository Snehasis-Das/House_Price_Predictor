import torch
from torch.utils.data import DataLoader, TensorDataset

from src import LinearRegressor
from src import train_model


def test_training_loop_runs():
    # Dummy data
    X = torch.randn(32, 4)
    y = torch.randn(32)

    dataset = TensorDataset(X, y)
    loader = DataLoader(dataset, batch_size=8)

    model = LinearRegressor(input_dim=4)

    # Train should run without error
    train_model(
        model=model,
        train_loader=loader,
        epochs=2,
        lr=1e-2,
        device="cpu",
    )
