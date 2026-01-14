import torch
from torch import nn
from torch.optim import Adam


def train_model(
    model,
    train_loader,
    epochs: int,
    lr: float,
    device: str = "cpu",
):
    """
    Train a regression model using MSE loss.

    Parameters
    ----------
    model : torch.nn.Module
        Regression model
    train_loader : DataLoader
        Training data loader
    epochs : int
        Number of training epochs
    lr : float
        Learning rate
    device : str
        cpu or cuda
    """

    model.to(device)
    model.train()

    criterion = nn.MSELoss()
    optimizer = Adam(model.parameters(), lr=lr)
    
    history = {"loss": []}

    for epoch in range(epochs):
        epoch_loss = 0.0
        for X, y in train_loader:
            X = X.to(device)
            y = y.to(device)

            optimizer.zero_grad()
            
            preds = model(X)
            loss = criterion(preds, y)
            
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
        
        avg_loss = epoch_loss / len(train_loader)
        history["loss"].append(avg_loss)

        print(f"[Epoch {epoch + 1}/{epochs}] Loss: {avg_loss:.4f}")

    return history
