import torch
import tempfile

from src import load_model, save_model


def test_model_save_and_load():
    input_dim = 5

    with tempfile.TemporaryDirectory() as tmpdir:
        model_path = f"{tmpdir}/model.pt"

        # Create and save model
        model = load_model(input_dim=input_dim, path=model_path)
        save_model(model, model_path)

        # Load model again
        loaded_model = load_model(input_dim=input_dim, path=model_path)

        # Same architecture
        assert isinstance(loaded_model, type(model))

        # Parameters should match
        for p1, p2 in zip(model.parameters(), loaded_model.parameters()):
            assert torch.equal(p1, p2)
