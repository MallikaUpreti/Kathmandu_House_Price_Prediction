
import os
import joblib
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# 1. Load the modeling dataset
DATA_PATH = "data/processed/kathmandu_modeling_data.csv"

df = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)


# 2. Separate input features and target
X = df.drop(columns=["price_npr"])
y = df["price_npr"]


# 3. Identify numerical and categorical columns
numeric_features = [
    "road_access_ft",
    "floor",
    "bedroom",
    "bathroom",
    "built_year_ad",
    "amenity_parking",
    "amenity_garden",
    "amenity_balcony",
    "amenity_power_backup",
    "amenity_earthquake_resistant",
    "amenity_drinking_water",
    "amenity_modular_kitchen",
    "amenity_terrace",
    "amenity_drainage",
    "amenity_garage"
]

categorical_features = [
    "location",
    "facing"
]


# 4. Create preprocessing pipelines
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("numeric", numeric_transformer, numeric_features),
    ("categorical", categorical_transformer, categorical_features)
])


# 5. Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))


# 6. Define machine learning models
models = {
    "Dummy Regressor": DummyRegressor(strategy="mean"),

    "Linear Regression": LinearRegression(),

    "Decision Tree": DecisionTreeRegressor(
        max_depth=8,
        min_samples_split=10,
        min_samples_leaf=5,
        random_state=42
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=200,
        max_depth=12,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
}


# 7. Train, cross-validate, and evaluate models
results = []
trained_models = {}

for name, model in models.items():

    print(f"\nTraining {name}...")

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    # Cross-validation using training data only
    cv_scores = cross_val_score(
        pipeline,
        X_train,
        y_train,
        cv=5,
        scoring="neg_mean_absolute_error",
        n_jobs=-1
    )

    cv_mae = -cv_scores.mean()

    # Train on the complete training set
    pipeline.fit(X_train, y_train)

    # Predict test data
    predictions = pipeline.predict(X_test)

    # Calculate evaluation metrics
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    results.append({
        "Model": name,
        "CV_MAE": cv_mae,
        "Test_MAE": mae,
        "Test_RMSE": rmse,
        "Test_R2": r2
    })

    trained_models[name] = pipeline

    print("Cross-validation MAE:", round(cv_mae, 2))
    print("Test MAE:", round(mae, 2))
    print("Test RMSE:", round(rmse, 2))
    print("Test R2:", round(r2, 4))


# 8. Compare model results
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="CV_MAE",
    ascending=True
)

print("\n========== MODEL COMPARISON ==========")
print(results_df.to_string(index=False))


# 9. Select the best model using cross-validation MAE
best_model_name = results_df.iloc[0]["Model"]
best_model = trained_models[best_model_name]

print("\nBest model:", best_model_name)


# 10. Save the best trained pipeline
os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

joblib.dump(best_model, "models/best_model.joblib")

results_df.to_csv(
    "reports/model_comparison.csv",
    index=False
)

print("\nBest model saved to: models/best_model.joblib")
print("Comparison saved to: reports/model_comparison.csv")
print("\nModel training completed successfully!")
