
import sys
from pathlib import Path

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

# ==================================================
# 1. PROJECT PATHS AND IMPORTS
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.predict import predict_price

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "kathmandu_modeling_data.csv"
COMPARISON_PATH = PROJECT_ROOT / "reports" / "model_comparison.csv"


# ==================================================
# 2. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Kathmandu Homes | Price Predictor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==================================================
# 3. CUSTOM DESIGN
# ==================================================

st.markdown("""
<style>
    .stApp {
        background-color: #f5f7fb;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    .main-title {
        color: #17324d;
        font-size: 34px;
        font-weight: 750;
        margin-bottom: 5px;
    }

    .subtitle {
        color: #64748b;
        font-size: 16px;
        margin-bottom: 25px;
    }

    .section-title {
        color: #17324d;
        font-size: 23px;
        font-weight: 650;
    }

    .result-card {
        background: linear-gradient(135deg, #17324d, #286090);
        padding: 30px;
        border-radius: 16px;
        text-align: center;
        color: white;
        margin-top: 15px;
        margin-bottom: 20px;
    }

    .result-label {
        font-size: 17px;
        color: #e0eaf3;
    }

    .result-price {
        font-size: 38px;
        font-weight: 750;
        color: white;
        margin: 12px 0;
    }

    .result-caption {
        font-size: 13px;
        color: #dbeafe;
    }

    div[data-testid="stMetric"] {
        background-color: white;
        padding: 18px;
        border-radius: 12px;
        border: 1px solid #e5e7eb;
    }

    div[data-testid="stForm"] {
        background-color: white;
        padding: 20px;
        border-radius: 14px;
        border: 1px solid #e5e7eb;
    }

    [data-testid="stSidebar"] {
        background-color: #eef2f7;
    }

    h1, h2, h3 {
        color: #17324d;
    }

</style>
""", unsafe_allow_html=True)


# ==================================================
# 4. LOAD DATA
# ==================================================

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


@st.cache_data
def load_comparison():
    return pd.read_csv(COMPARISON_PATH)


data = load_data()
comparison = load_comparison()


# ==================================================
# 5. HELPER FUNCTIONS
# ==================================================

def format_npr(value):
    if value >= 10_000_000:
        return f"Rs. {value / 10_000_000:.2f} Crore"

    elif value >= 100_000:
        return f"Rs. {value / 100_000:.2f} Lakh"

    return f"Rs. {value:,.0f}"


def create_price_chart():
    fig, ax = plt.subplots(figsize=(8, 4))

    ax.hist(
        data["price_npr"] / 10_000_000,
        bins=25,
        edgecolor="white",
        linewidth=1.2
    )

    ax.set_xlabel("Asking Price (Crore NPR)")
    ax.set_ylabel("Number of Houses")
    ax.set_title("Residential House Price Distribution")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    return fig


# ==================================================
# 6. SIDEBAR NAVIGATION
# ==================================================

st.sidebar.markdown(
    "<h2 style='color:#17324d;'>🏠 Kathmandu Homes</h2>",
    unsafe_allow_html=True
)

st.sidebar.caption("House Price Prediction System")

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Home Dashboard",
        "Price Prediction",
        "Model Comparison",
        "Data Analysis",
        "About Project"
    ]
)

st.sidebar.markdown("---")



# ==================================================
# 7. HOME DASHBOARD
# ==================================================

if page == "Home Dashboard":

    st.markdown(
        '<div class="main-title">Kathmandu House Price Prediction</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Machine Learning Based Residential Property Price Estimation</div>',
        unsafe_allow_html=True
    )

    # Dashboard metrics

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Residential Listings",
            f"{len(data):,}"
        )

    with col2:
        st.metric(
            "Median Asking Price",
            format_npr(data["price_npr"].median())
        )

    with col3:
        st.metric(
            "Average Bedrooms",
            f"{data['bedroom'].mean():.1f}"
        )

    st.markdown("---")

    st.markdown(
        '<div class="section-title">Dataset Overview</div>',
        unsafe_allow_html=True
    )

    left, right = st.columns(2)

    with left:
        st.subheader("House Price Distribution")

        fig = create_price_chart()
        st.pyplot(fig)
        plt.close(fig)

    with right:
        st.subheader("Top 10 Locations")

        location_counts = data["location"].value_counts().head(10)

        fig, ax = plt.subplots(figsize=(8, 4))

        location_counts.sort_values().plot(
            kind="barh",
            ax=ax
        )

        ax.set_xlabel("Number of Listings")
        ax.set_ylabel("Location")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.markdown("---")

    st.info(
        "This dashboard presents historical residential house asking-price "
        "listings from Kathmandu. Model predictions are estimates and "
        "should not be treated as official property valuations."
    )


# ==================================================
# 8. PRICE PREDICTION
# ==================================================

elif page == "Price Prediction":

    st.title("🏡 House Price Prediction")

    st.write(
        "Enter the property details below to estimate its asking price."
    )

    locations = sorted(data["location"].dropna().unique().tolist())
    facings = sorted(data["facing"].dropna().unique().tolist())

    amenity_labels = {
        "amenity_parking": "Parking",
        "amenity_garden": "Garden",
        "amenity_balcony": "Balcony",
        "amenity_power_backup": "Power Backup",
        "amenity_earthquake_resistant": "Earthquake Resistant",
        "amenity_drinking_water": "Drinking Water",
        "amenity_modular_kitchen": "Modular Kitchen",
        "amenity_terrace": "Terrace",
        "amenity_drainage": "Drainage",
        "amenity_garage": "Garage"
    }

    with st.form("prediction_form"):

        st.subheader("📍 Location Details")

        col1, col2 = st.columns(2)

        with col1:
            location = st.selectbox(
                "Property Location",
                locations
            )

        with col2:
            facing = st.selectbox(
                "House Facing",
                facings
            )

        st.markdown("---")

        st.subheader("🏠 Property Information")

        col1, col2 = st.columns(2)

        with col1:

            road_access_ft = st.number_input(
                "Road Access (Feet)",
                min_value=1.0,
                max_value=100.0,
                value=13.0,
                step=1.0
            )

            floor = st.number_input(
                "Number of Floors",
                min_value=1.0,
                max_value=10.0,
                value=2.5,
                step=0.5
            )

            bedroom = st.number_input(
                "Number of Bedrooms",
                min_value=1,
                max_value=20,
                value=4
            )

        with col2:

            bathroom = st.number_input(
                "Number of Bathrooms",
                min_value=1,
                max_value=15,
                value=3
            )

            built_year_ad = st.number_input(
                "Year Built (AD)",
                min_value=1950,
                max_value=2023,
                value=2015,
                step=1
            )

        st.markdown("---")

        st.subheader("✨ Property Amenities")

        amenity_values = {}

        amenity_cols = st.columns(2)

        for index, (column, label) in enumerate(amenity_labels.items()):

            with amenity_cols[index % 2]:

                amenity_values[column] = int(
                    st.checkbox(label, value=False)
                )

        st.markdown("---")

        submitted = st.form_submit_button(
            "Estimate House Price",
            use_container_width=True,
            type="primary"
        )

    # Prediction result

    if submitted:

        property_features = {
            "location": location,
            "road_access_ft": road_access_ft,
            "facing": facing,
            "floor": floor,
            "bedroom": bedroom,
            "bathroom": bathroom,
            "built_year_ad": built_year_ad,
            **amenity_values
        }

        try:

            prediction = predict_price(property_features)

            st.markdown("---")

            result_html = """
            <div class="result-card">
                <div class="result-label">
                    Estimated House Asking Price
                </div>
                <div class="result-price">
                    PRICE_PLACEHOLDER
                </div>
                <div class="result-caption">
                    Machine Learning Prediction | Kathmandu, Nepal
                </div>
            </div>
            """

            result_html = result_html.replace(
                "PRICE_PLACEHOLDER",
                format_npr(prediction)
            )

            st.markdown(
                result_html,
                unsafe_allow_html=True
            )

            st.subheader("Property Summary")

            col1, col2, col3, col4 = st.columns(4)

            col1.metric("Bedrooms", bedroom)
            col2.metric("Bathrooms", bathroom)
            col3.metric("Floors", floor)
            col4.metric("Road Access", f"{road_access_ft} ft")

            st.write(f"**Location:** {location}")
            st.write(f"**Facing:** {facing}")

            st.markdown("---")

            st.info(
                "The estimate is generated using the saved Random Forest "
                "model trained on historical Kathmandu residential "
                "asking-price listings."
            )

            st.warning(
                "This is an estimated asking price, not a guaranteed "
                "selling price or official property valuation. Actual "
                "market prices may differ."
            )

        except Exception as error:

            st.error(f"Prediction failed: {error}")

    st.caption(
        "Note: Land area and built-up area are excluded from this model "
        "because the dataset contains substantial missing or inconsistent values."
    )


# ==================================================
# 9. MODEL COMPARISON
# ==================================================

elif page == "Model Comparison":

    st.title("📊 Model Performance Comparison")

    st.write(
        "Comparison of the machine learning models using "
        "cross-validation and a separate test dataset."
    )

    st.markdown("---")

    # Format metrics for easier reading

    display_comparison = comparison.copy()

    metric_columns = [
        "CV_MAE",
        "Test_MAE",
        "Test_RMSE"
    ]

    for column in metric_columns:
        display_comparison[column] = (
            display_comparison[column] / 1_000_000
        ).round(2)

    display_comparison["Test_R2"] = (
        display_comparison["Test_R2"].round(3)
    )

    display_comparison = display_comparison.rename(
        columns={
            "CV_MAE": "CV MAE (Million NPR)",
            "Test_MAE": "Test MAE (Million NPR)",
            "Test_RMSE": "Test RMSE (Million NPR)",
            "Test_R2": "Test R²"
        }
    )

    st.subheader("Model Evaluation Results")

    st.dataframe(
        display_comparison,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Lower MAE and RMSE are better. Higher R² is generally better."
    )

    st.markdown("---")

    st.subheader("Test MAE Comparison")

    fig, ax = plt.subplots(figsize=(9, 5))

    original_comparison = comparison.copy()

    ax.bar(
        original_comparison["Model"],
        original_comparison["Test_MAE"] / 1_000_000,
        edgecolor="white"
    )

    ax.set_ylabel("Mean Absolute Error (Million NPR)")
    ax.set_xlabel("Machine Learning Model")
    ax.set_title("Test MAE by Model")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.tick_params(axis="x", rotation=15)

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.markdown("---")

    st.subheader("Selected Model")

    st.success("Random Forest Regressor")

    st.write(
        "Random Forest was selected because it achieved the lowest "
        "cross-validation MAE among the models tested."
    )

    st.write(
        "**Test MAE:** Approximately NPR 13.42 million."
    )

    st.write(
        "**Test R²:** Approximately 0.215."
    )

    st.info(
        "Linear Regression achieved a slightly lower test MAE on this "
        "particular test split. Model selection was based on cross-validation, "
        "not on repeatedly comparing test-set results."
    )


# ==================================================
# 10. DATA ANALYSIS
# ==================================================

elif page == "Data Analysis":

    st.title("📈 Data Analysis")

    st.write(
        "Explore the cleaned Kathmandu residential property dataset."
    )

    st.markdown("---")

    st.subheader("Dataset Preview")

    st.dataframe(
        data.head(20),
        use_container_width=True,
        hide_index=True
    )

    st.markdown("---")

    st.subheader("Numerical Summary")

    st.dataframe(
        data.describe().round(2),
        use_container_width=True
    )

    st.markdown("---")

    st.subheader("Missing Values")

    missing_values = data.isnull().sum()

    missing_df = pd.DataFrame({
        "Column": missing_values.index,
        "Missing Values": missing_values.values
    })

    st.dataframe(
        missing_df,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("---")

    st.subheader("House Price Distribution")

    fig = create_price_chart()
    st.pyplot(fig)
    plt.close(fig)

    st.info(
        "The distribution is right-skewed: most listings are concentrated "
        "in lower price ranges, while fewer properties have very high asking prices."
    )

    st.markdown("---")

    st.subheader("Average Asking Price by Location")

    location_prices = (
        data.groupby("location")["price_npr"]
        .mean()
        .sort_values(ascending=False)
        .head(10)
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    location_prices.sort_values().div(10_000_000).plot(
        kind="barh",
        ax=ax
    )

    ax.set_xlabel("Average Asking Price (Crore NPR)")
    ax.set_ylabel("Location")
    ax.set_title("Top 10 Locations by Average Asking Price")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


# ==================================================
# 11. ABOUT PROJECT
# ==================================================


elif page == "About Project":

    st.title("ℹ️ About This Project")

    st.markdown("""
    ## Kathmandu House Price Prediction Using Machine Learning

    This project aims to estimate residential house asking prices
    in Kathmandu, Nepal, using supervised machine learning regression
    techniques.

    The application analyzes historical property listings and estimates
    asking prices based on property characteristics.

    ---
    """)

    st.subheader("🎯 Project Objectives")

    st.markdown("""
    - Analyze residential property listing data.
    - Clean and preprocess the dataset.
    - Perform Exploratory Data Analysis (EDA).
    - Engineer useful property features.
    - Train and compare machine learning models.
    - Evaluate model performance.
    - Develop an interactive house price prediction application.
    """)

    st.markdown("---")

    st.subheader("📊 Dataset Information")

    st.markdown("""
    **Dataset:** House Price Dataset Nepal

    **Source:** [Kaggle - House Price Dataset Nepal](https://www.kaggle.com/datasets/nishanpokh/house-price-dataset-nepal)

    - Original dataset: 3,418 records.
    - Final residential modeling dataset: 1,519 records.
    - Target variable: `price_npr`.
    - Learning type: Supervised Learning.
    - Problem type: Regression.
    - Prediction output: Estimated house asking price in NPR.

    The dataset includes property information such as location,
    road access, floor, bedrooms, bathrooms, facing direction,
    construction year and amenities.
    """)

    st.markdown("---")

    st.subheader("🧹 Data Preparation")

    st.markdown("""
    - Removed unsuitable property listings.
    - Filtered residential properties in Kathmandu.
    - Cleaned and standardized property information.
    - Handled missing values using preprocessing pipelines.
    - Converted property characteristics into numerical and
      categorical features.
    - Extracted binary features from property amenities.

    **Note:** Land area and built-up area were excluded because
    of substantial missing and inconsistent data.
    """)

    st.markdown("---")

    st.subheader("🤖 Machine Learning Models")

    st.markdown("""
    The following regression algorithms were trained and compared:

    1. Linear Regression
    2. Decision Tree Regressor
    3. Random Forest Regressor

    A Dummy Regressor was also used as a baseline model.
    """)

    st.markdown("---")

    st.subheader("🔬 Project Methodology")

    st.markdown("""
    The project follows the CRISP-DM methodology:

    1. **Business Understanding:** Define the house price estimation problem.
    2. **Data Understanding:** Explore the dataset and its characteristics.
    3. **Data Preparation:** Clean data and engineer useful features.
    4. **Modeling:** Train and compare regression algorithms.
    5. **Evaluation:** Evaluate models using cross-validation and test metrics.
    6. **Deployment:** Save the trained pipeline and integrate it
       into a Streamlit application.
    """)

    st.markdown("---")

    st.subheader("📈 Model Evaluation")

    st.write("Models were evaluated using the following metrics:")

    st.markdown("""
    - **MAE:** Mean Absolute Error.
    - **RMSE:** Root Mean Squared Error.
    - **R²:** Coefficient of Determination.
    """)

    evaluation_data = pd.DataFrame({
        "Model": [
            "Linear Regression",
            "Decision Tree",
            "Random Forest"
        ],
        "Test MAE (Million NPR)": [
            13.14, 16.05, 13.42
        ],
        "Test RMSE (Million NPR)": [
            18.93, 23.79, 19.57
        ],
        "Test R²": [
            0.266, -0.161, 0.215
        ]
    })

    st.dataframe(
        evaluation_data,
        use_container_width=True,
        hide_index=True
    )

    st.success("Selected Model: Random Forest Regressor")

    st.write(
        "Random Forest was selected because it achieved the lowest "
        "five-fold cross-validation MAE of approximately NPR 14.39 million."
    )

    st.info(
        "Linear Regression achieved a slightly lower test MAE. "
        "However, model selection was based on cross-validation "
        "performance rather than the test-set result."
    )

    st.markdown("---")

    st.subheader("🛠️ Technologies Used")

    st.markdown("""
    - Python
    - Pandas and NumPy
    - Scikit-learn
    - Matplotlib and Seaborn
    - Streamlit
    - Joblib
    - Docker
    """)

    st.markdown("---")

    st.subheader("🚀 Application Features")

    st.markdown("""
    - Home Dashboard
    - House Price Prediction
    - Model Comparison
    - Data Analysis
    - About Project

    The application loads a saved machine learning pipeline
    and generates estimated house asking prices from user-provided
    property characteristics.
    """)

    st.markdown("---")

    st.subheader("⚠️ Project Limitations")

    st.markdown("""
    - The dataset contains historical asking prices, not verified
      transaction prices.
    - Some property features contain missing values.
    - Land area and built-up area are excluded from the current model.
    - The model has limited predictive performance.
    - Listing prices may change over time and may not represent
      current market values.
    - Predictions should not be treated as professional property valuations.
    """)

    st.markdown("---")

    st.subheader("📌 Conclusion")

    st.markdown("""
    This project demonstrates the application of machine learning
    to a real-world residential property price estimation problem.

    It combines data analysis, feature engineering, regression modeling,
    model evaluation and application development to create an interactive
    house price prediction system.
    """)
