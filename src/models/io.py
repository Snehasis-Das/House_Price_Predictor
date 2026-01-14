import torch
from pathlib import Path

from src.models.regressor import LinearRegressor


def _to_path(path):
    """
    Normalize path input to Path.
    """
    if isinstance(path, Path):
        return path
    return Path(path)


def load_model(
    input_dim: int,
    path,
    device: str = "cpu",
):
    """
    Load model if weights exist, otherwise return a new model.
    """
    path = _to_path(path)

    model = LinearRegressor(input_dim=input_dim)

    if path.exists():
        state = torch.load(path, map_location=device)
        model.load_state_dict(state)

    model.to(device)
    model.eval()
    return model


def save_model(model, path):
    """
    Save model weights to disk.
    """
    path = _to_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
