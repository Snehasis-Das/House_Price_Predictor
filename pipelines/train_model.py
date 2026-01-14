from src.config import (
    TRAIN_VECTORS_PATH,
    MODEL_PATH,
    BATCH_SIZE
)
from src import get_dataloader
from src import load_model, save_model
from src import train_model

# =========================
# Training hyperparameters
# =========================
LEARNING_RATE = 1e-3
EPOCHS = 100

def main():
    # Load training data
    train_loader = get_dataloader(
        TRAIN_VECTORS_PATH,
        batch_size=BATCH_SIZE,
        shuffle=True,
    )

    # Infer input dimension
    sample_X, _ = next(iter(train_loader))
    input_dim = sample_X.shape[1]

    # Load or create model
    model = load_model(
        input_dim=input_dim,
        path=MODEL_PATH,
        device="cpu",
    )

    # Train
    train_model(
        model=model,
        train_loader=train_loader,
        epochs=EPOCHS,
        lr=LEARNING_RATE,
        device="cpu",
    )

    # Save model
    save_model(model, MODEL_PATH)

    print("Model training completed.")


if __name__ == "__main__":
    main()
