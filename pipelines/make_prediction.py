import torch

from src.config import MODEL_PATH, SCALER_PATH, TARGET_SCALER_PATH
from src import load_model
from src.preprocessing.scaler import StandardScaler


FEATURES = [
    ("Bedrooms", "Number of bedrooms"),
    ("Bathrooms", "Number of bathrooms"),
    ("Living Area", "Living area (sq ft)"),
    ("Lot Area", "Lot area (sq ft)"),
    ("Floors", "Number of floors"),
    ("Waterfront", "Waterfront present (0 or 1)"),
    ("Views", "Number of views"),
    ("Condition", "Condition of the house (1–5)"),
    ("Grade", "Grade of the house"),
    ("House Area (no basement)", "Area excluding basement"),
    ("Basement Area", "Area of basement"),
    ("Built Year", "Year built"),
    ("Renovation Year", "Year renovated (0 if never)"),
    ("Postal Code", "Postal code"),
    ("Latitude", "Latitude"),
    ("Longitude", "Longitude"),
    ("Living Area Renovated", "Living area after renovation"),
    ("Lot Area Renovated", "Lot area after renovation"),
    ("Schools Nearby", "Number of schools nearby"),
    ("Airport Distance", "Distance from airport"),
]


def prompt_user_for_features():
    print("\nEnter house details:\n")
    values = []

    for name, desc in FEATURES:
        while True:
            try:
                val = float(input(f"{name} ({desc}): "))
                values.append(val)
                break
            except ValueError:
                print("Please enter a valid number.")

    return torch.tensor(values, dtype=torch.float32).unsqueeze(0)


def main():
    # 1. Get user input
    X = prompt_user_for_features()

    # 2. Load feature scaler and normalize
    scaler_X = StandardScaler.load(SCALER_PATH)
    X = scaler_X.transform(X)

    # 3. Load model
    input_dim = X.shape[1]
    model = load_model(
        input_dim=input_dim,
        path=MODEL_PATH,
        device="cpu",
    )

    # 4. Predict (scaled)
    with torch.no_grad():
        y_scaled = model(X)

    # 5. Inverse-scale target
    scaler_y = StandardScaler.load(TARGET_SCALER_PATH)
    y_real = scaler_y.inverse_transform(
        y_scaled.unsqueeze(1)
    ).squeeze(1)

    print("\n==============================")
    print(f"Predicted House Price: {y_real.item():,.2f}")
    print("==============================\n")


if __name__ == "__main__":
    main()
