from src.config import TEST_VECTORS_PATH, MODEL_PATH, BATCH_SIZE
from src import get_dataloader
from src import load_model
from src import evaluate_model


def main():
    # Load test data
    test_loader = get_dataloader(
        TEST_VECTORS_PATH,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    # Infer input dimension
    sample_X, _ = next(iter(test_loader))
    input_dim = sample_X.shape[1]

    # Load model
    model = load_model(
        input_dim=input_dim,
        path=MODEL_PATH,
        device="cpu",
    )

    # Evaluate
    metrics = evaluate_model(
        model=model,
        data_loader=test_loader,
        device="cpu",
    )

    print("Evaluation Results:")
    print(f"MSE  : {metrics['mse']:.4f}")
    print(f"RMSE : {metrics['rmse']:.4f}")


if __name__ == "__main__":
    main()
