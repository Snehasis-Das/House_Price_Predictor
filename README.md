🏠 House Price Predictor (Linear Regression)

A clean, end-to-end machine learning regression project that predicts house prices from numeric features using Linear Regression.
Designed with proper ML discipline, reproducibility, testing, and a user-friendly CLI.

This project is suitable for internship evaluation and can be extended later for production use.

📌 Overview

The pipeline follows a correct and standard ML workflow:

1. Prepare raw data once (train/test split + scaling)
2. Train a linear regression model
3. Evaluate using regression metrics
4. Predict house prices via an interactive CLI

Key highlights:

1. No data leakage
2. Feature & target scaling
3. Modular architecture
4. Fully tested core modules
5. Simple, explainable model

⚙️ Setup
    python -m venv venv
    venv\Scripts\activate   # Windows
    pip install -r requirements.txt

🚀 Usage

(User must first load the dataset csv and store it in data/raw. we have used Indian housing dataset from kaggle)

1️⃣ Prepare Data (one-time step)
    python -m pipelines.prepare_data

1. Loads raw CSV
2. Drops non-predictive columns
3. Splits train/test
4. Scales features and target
5. Saves tensors and scalers

2️⃣ Train Model
    python -m pipelines.train_model

1. Trains a linear regression model
2. Uses MSE loss
3. Saves trained weights

3️⃣ Evaluate Model
    python -m pipelines.evaluate_model

1. Outputs metrics such as:
    MSE  : 0.42
    RMSE : 0.65

(Metrics are computed in scaled target space, which is standard for stable training.)

4️⃣ Predict House Price (Interactive CLI)
    python -m pipelines.make_prediction

1. You’ll be prompted feature by feature, for example:

Bedrooms (Number of bedrooms): 4
Bathrooms (Number of bathrooms): 2.5
Living Area (sq ft): 2920
...
Airport Distance: 51

2. Output:

Predicted House Price: 931,138.38


3. Input validation included
4. Output is de-normalized to real price scale

🧠 Model Details

1. Model: Linear Regression (PyTorch)
2. Loss: Mean Squared Error (MSE)
3. Scaling:
    Features: StandardScaler (mean/std from training data)
    Target (Price): StandardScaler (inverse-transformed at prediction)
4. Why Linear Regression?
    Matches evaluator requirements
    Interpretable baseline
    Demonstrates correct ML fundamentals

🧪 Testing

All core components are unit-tested using pytest.

    pytest

1. Tests cover:

    Data preparation
    Dataset & DataLoader
    Model forward pass
    Training loop
    Evaluation metrics

⚠️ Notes on Accuracy

This project uses a baseline linear model.
Predictions reflect average trends, not complex real-estate interactions.

The goal is to demonstrate:

1. correct regression setup
2. clean engineering
3. explainable results
4. not to maximize market-grade accuracy.

✅ Status

✔ End-to-end pipeline complete
✔ Tests passing
✔ Internship-ready
✔ Easily extensible (regularization, feature engineering, non-linear models)

📄 License

For educational and evaluation purposes.