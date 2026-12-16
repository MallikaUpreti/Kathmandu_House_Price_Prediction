
import joblib
import pandas as pd
from pathlib import Path

MODEL_PATH = "models/best_model.joblib"
DATA_PATH = "data/processed/kathmandu_modeling_data.csv"


def load_model():
    """Load the saved preprocessing and prediction pipeline."""
    return joblib.load(MODEL_PATH)


def predict_price(property_features):
    """Predict a house asking price."""
    model = load_model()
    input_data = pd.DataFrame([property_features])
    prediction = model.predict(input_data)

    return float(prediction[0])


if __name__ == "__main__":

    # Load the dataset
    data = pd.read_csv(DATA_PATH)

    # Load the trained model once
    model = load_model()

    # Select five actual records
    sample_data = data.sample(n=5, random_state=42)

    # Separate input features and actual prices
    X_sample = sample_data.drop(columns=["price_npr"])
    actual_prices = sample_data["price_npr"]

    # Predict prices
    predictions = model.predict(X_sample)

    # Compare actual and predicted prices
    results = pd.DataFrame({
        "Actual_Price_NPR": actual_prices.values,
        "Predicted_Price_NPR": predictions
    })

    results["Absolute_Error_NPR"] = (
        results["Actual_Price_NPR"] -
        results["Predicted_Price_NPR"]
    ).abs()

    print("\nHOUSE PRICE PREDICTION VERIFICATION")
    print("=" * 65)

    print(results.round(0).to_string(index=False))

    print("\nAVERAGE ERROR")
    print("=" * 65)

    mae = results["Absolute_Error_NPR"].mean()

    print(f"Mean Absolute Error: NPR {mae:,.2f}")
