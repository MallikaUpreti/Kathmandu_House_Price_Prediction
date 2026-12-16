# Kathmandu House Price Prediction Using Machine Learning

## 1. Project Overview

Kathmandu House Price Prediction is a machine learning project that estimates residential house asking prices in Kathmandu, Nepal.

The project uses historical property listing data and supervised machine learning regression algorithms to estimate prices based on property characteristics.

The application provides an interactive interface built with Streamlit, allowing users to enter property details and receive estimated asking prices in Nepalese Rupees (NPR).

## 2. Project Objectives

- Analyze residential property listing data.
- Clean and preprocess the dataset.
- Perform Exploratory Data Analysis (EDA).
- Engineer useful property features.
- Train and compare regression models.
- Evaluate model performance.
- Develop an interactive house price prediction application.
- Package the application using Docker.

## 3. Dataset Information

**Dataset:** House Price Dataset Nepal

**Source:** [Kaggle – House Price Dataset Nepal](https://www.kaggle.com/datasets/nishanpokh/house-price-dataset-nepal)

- Original dataset: 3,418 records.
- Final residential modeling dataset: 1,519 records.
- Target variable: `price_npr`.
- Learning type: Supervised Learning.
- Problem type: Regression.
- Output: Estimated house asking price in NPR.

The dataset includes property information such as location, road access, facing direction, floors, bedrooms, bathrooms, construction year and amenities.

**Dataset licence:** The Kaggle dataset licence must be checked before redistribution or public sharing of the dataset. This project does not claim that the dataset is openly licensed.

## 4. Project Structure

```text
Kathmandu_House_Price_Prediction/
│
├── app/
│   └── app.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   └── best_model.joblib
│
├── notebooks/
│   ├── 01_eda.ipynb
│   └── 02_modeling.ipynb
│
├── reports/
│   └── model_comparison.csv
│
├── src/
│   ├── data.py
│   ├── features.py
│   ├── train.py
│   ├── predict.py
│   └── inspect_data.py
│
├── .dockerignore
├── .gitignore
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

## 5. Methodology

The project follows the CRISP-DM methodology:

1. **Business Understanding:** Define the residential house price estimation problem.
2. **Data Understanding:** Explore the dataset, features and missing values.
3. **Data Preparation:** Clean the dataset, filter residential listings and engineer features.
4. **Modeling:** Train and compare machine learning regression algorithms.
5. **Evaluation:** Evaluate models using cross-validation and test-set metrics.
6. **Deployment:** Save the trained pipeline and integrate it into a Streamlit application.

## 6. Data Preparation and Feature Engineering

The data preparation process includes:

- Filtering residential property listings in Kathmandu.
- Removing unsuitable listings.
- Cleaning and standardizing property information.
- Converting road access into feet.
- Processing numerical and categorical features.
- Extracting binary features from property amenities.
- Handling missing values through machine learning preprocessing pipelines.

Land area and built-up area were excluded from the current model because of substantial missing and inconsistent data.

## 7. Machine Learning Models

The following models were trained and compared:

1. Dummy Regressor (baseline)
2. Linear Regression
3. Decision Tree Regressor
4. Random Forest Regressor

A preprocessing pipeline was used for missing-value imputation, numerical scaling and categorical encoding.

The best pipeline was saved using Joblib.

## 8. Model Evaluation

The models were evaluated using:

- **MAE:** Mean Absolute Error.
- **RMSE:** Root Mean Squared Error.
- **R²:** Coefficient of Determination.

### Model Comparison Results

| Model | Test MAE (NPR) | Test RMSE (NPR) | Test R² |
|---|---:|---:|---:|
| Linear Regression | 13,140,084.80 | 18,927,591.36 | 0.266 |
| Decision Tree | 16,052,021.12 | 23,793,677.00 | -0.161 |
| Random Forest | 13,420,770.48 | 19,567,731.41 | 0.215 |

**Selected Model: Random Forest Regressor**

Random Forest was selected because it achieved the lowest five-fold cross-validation MAE of approximately NPR 14.39 million.

Linear Regression achieved a slightly lower MAE on the separate test set. However, model selection was based on cross-validation performance.

## 9. Application Features

The Streamlit application includes:

- **Home Dashboard:** Displays dataset statistics and visual summaries.
- **Price Prediction:** Accepts property details and estimates house asking prices.
- **Model Comparison:** Displays model evaluation metrics and comparison charts.
- **Data Analysis:** Displays dataset previews, numerical summaries, missing values and visualizations.
- **About Project:** Explains the project's objectives, methodology, technologies and limitations.

## 10. Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- Joblib
- Docker
- Git and GitHub

## 11. Installation and Setup

### Prerequisites

- Python 3.14
- Git
- Visual Studio Code (recommended)

### Step 1: Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Kathmandu_House_Price_Prediction
```

Replace `YOUR_GITHUB_REPOSITORY_URL` with your actual GitHub repository URL after publishing the project.

### Step 2: Create a virtual environment

```bash
python3 -m venv .venv
```

### Step 3: Activate the virtual environment

For macOS and Linux:

```bash
source .venv/bin/activate
```

### Step 4: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Run the Streamlit application

```bash
streamlit run app/app.py
```

Open the application in your browser:

```text
http://localhost:8501
```

## 12. Running with Docker

Docker is used to package and run the application in a container.

### Prerequisites

Install and start Docker Desktop.

### Build and start the application

From the project root directory, run:

```bash
docker compose up --build
```

Open the application:

```text
http://localhost:8501
```

### Run in the background

```bash
docker compose up --build -d
```

### Check the running container

```bash
docker compose ps
```

### Check project files inside the container

```bash
docker compose exec house-price-app ls -la
```

### Test the prediction module inside Docker

```bash
docker compose exec house-price-app python src/predict.py
```

### Stop the application

```bash
docker compose down
```

## 13. Limitations

- The dataset contains historical asking prices, not verified transaction prices.
- Some property features contain missing values.
- Land area and built-up area are excluded from the current model.
- The model has limited predictive performance.
- Listing prices may change over time and may not represent current market values.
- Predictions should not be treated as professional property valuations.

## 14. Conclusion

This project demonstrates the application of machine learning to a real-world residential property price estimation problem.

It combines data analysis, feature engineering, regression modeling, model evaluation and application deployment to create an interactive house price prediction system.



