import pandas as pd
import torch
from sklearn.model_selection import train_test_split

from src.config import (
    RAW_DATA_PATH,
    TRAIN_VECTORS_PATH,
    TEST_VECTORS_PATH,
    SCALER_PATH,
    TARGET_SCALER_PATH,
    TEST_SIZE,
    RANDOM_SEED,
)

from src.preprocessing.scaler import StandardScaler


# Columns to drop (non-predictive)
DROP_COLUMNS = ["id", "Date"]

# Target column
TARGET_COLUMN = "Price"


def prepare_data():
    """
    One-time data preparation pipeline.

    - Load raw CSV
    - Drop unused columns
    - Train/test split
    - Normalize features using training statistics
    - Save prepared tensors and scaler
    """

    # --------------------------------------------------
    # 1. Load raw dataset
    # --------------------------------------------------
    df = pd.read_csv(RAW_DATA_PATH)

    # --------------------------------------------------
    # 2. Drop unnecessary columns
    # --------------------------------------------------
    df = df.drop(columns=DROP_COLUMNS, errors="ignore")

    # --------------------------------------------------
    # 3. Separate features and target
    # --------------------------------------------------
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    # --------------------------------------------------
    # 4. Train/test split
    # --------------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
    )

    # --------------------------------------------------
    # 5. Convert to tensors
    # --------------------------------------------------
    X_train = torch.tensor(X_train.values, dtype=torch.float32)
    X_test = torch.tensor(X_test.values, dtype=torch.float32)
    y_train = torch.tensor(y_train.values, dtype=torch.float32)
    y_test = torch.tensor(y_test.values, dtype=torch.float32)

    # --------------------------------------------------
    # 6. Normalize features using training data only
    # --------------------------------------------------
    scaler_X = StandardScaler()
    X_train = scaler_X.fit_transform(X_train)
    X_test = scaler_X.transform(X_test)

    # --------------------------------------------------
    # 7. Normalize target using training data only
    # --------------------------------------------------
    scaler_y = StandardScaler()
    y_train = scaler_y.fit_transform(y_train.unsqueeze(1)).squeeze(1)
    y_test = scaler_y.transform(y_test.unsqueeze(1)).squeeze(1)

    # --------------------------------------------------
    # 8. Save prepared data
    # --------------------------------------------------
    TRAIN_VECTORS_PATH.parent.mkdir(parents=True, exist_ok=True)
    TEST_VECTORS_PATH.parent.mkdir(parents=True, exist_ok=True)

    torch.save({"X": X_train, "y": y_train}, TRAIN_VECTORS_PATH)
    torch.save({"X": X_test, "y": y_test}, TEST_VECTORS_PATH)

    # --------------------------------------------------
    # 9. Save scaler
    # --------------------------------------------------
    scaler_X.save(SCALER_PATH)
    scaler_y.save(TARGET_SCALER_PATH)

    print("Data preparation completed successfully.")
