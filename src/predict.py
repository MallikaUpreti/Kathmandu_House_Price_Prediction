
import joblib
import pandas as pd

MODEL_PATH = "models/best_model.joblib"


def load_model():
    """Load the saved preprocessing and prediction pipeline."""
    return joblib.load(MODEL_PATH)


def predict_price(property_features):
    """
    Predict a house asking price.

    property_features must contain the same input columns
    used during model training.
    """
    model = load_model()

    input_data = pd.DataFrame([property_features])

    prediction = model.predict(input_data)

    return float(prediction[0])


if __name__ == "__main__":

    # Use an existing property record to test the saved model.
    data = pd.read_csv(
        "data/processed/kathmandu_modeling_data.csv"
    )

    sample = data.drop(columns=["price_npr"]).iloc[0].to_dict()

    predicted_price = predict_price(sample)
    actual_price = data.iloc[0]["price_npr"]

    print("Prediction module tested successfully!")
    print(f"Actual asking price: NPR {actual_price:,.0f}")
    print(f"Predicted asking price: NPR {predicted_price:,.0f}")
