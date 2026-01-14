import torch
from torch import nn


def evaluate_model(model, data_loader, device: str = "cpu"):
    """
    Evaluate regression model using MSE and RMSE.

    Parameters
    ----------
    model : torch.nn.Module
        Trained regression model
    data_loader : DataLoader
        Test data loader
    device : str
        cpu or cuda

    Returns
    -------
    dict
        {"mse": float, "rmse": float}
    """

    model.to(device)
    model.eval()

    criterion = nn.MSELoss(reduction="sum")

    total_loss = 0.0
    total_samples = 0

    with torch.no_grad():
        for X, y in data_loader:
            X = X.to(device)
            y = y.to(device)

            preds = model(X)
            loss = criterion(preds, y)

            total_loss += loss.item()
            total_samples += y.size(0)

    mse = total_loss / total_samples
    rmse = mse ** 0.5

    return {
        "mse": mse,
        "rmse": rmse,
    }
