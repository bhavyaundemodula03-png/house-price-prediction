# House Price Prediction — MLOps Pipeline

A modular, end-to-end machine learning pipeline for predicting house prices, built as part of an MLOps lab. The project covers data preprocessing, model training, evaluation, and deployment via a Flask web application.

## Project Overview

This repository contains two complete pipelines:

1. **Base Version** — follows the standard lab manual structure using a clean, beginner-friendly regression dataset (Area, Bedrooms, Bathrooms, Parking, Age → Price).
2. **Enhanced Version (v2)** — extends the project using a real-world housing dataset with mixed categorical and numerical features, comparing multiple models and adding a feature importance analysis and a polished interactive web app.

## Project Structure

```
HousePricePrediction/
├── data/
│   ├── raw/                  # Original datasets
│   └── processed/            # Cleaned, encoded datasets
├── preprocessing/
│   ├── preprocess.py         # Base pipeline preprocessing
│   └── preprocess_v2.py      # Enhanced pipeline preprocessing (categorical encoding)
├── training/
│   ├── train.py              # Base pipeline: Linear Regression
│   ├── train_v2.py           # Enhanced pipeline: Linear Regression vs Random Forest
│   └── feature_importance.py # Generates feature impact chart
├── evaluation/
│   └── evaluate.py           # R² score evaluation
├── deployment/
│   ├── app.py                # Base Flask REST API
│   └── app_v2.py             # Enhanced Flask web app with prediction form + chart
├── models/                   # Serialized trained models (.pkl)
└── outputs/                  # Evaluation reports and generated charts
```

## Datasets

- **Base:** [House Price Regression Dataset](https://www.kaggle.com/datasets/prokshitha/home-value-insights) — clean, beginner-friendly, strong linear relationships.
- **Enhanced (v2):** [Housing Prices Dataset](https://www.kaggle.com/datasets/yasserh/housing-prices-dataset) — real housing data with categorical features (furnishing status, amenities, location).

## Results

| Version | Model | R² Score |
|---|---|---|
| Base | Linear Regression | 0.9985 |
| Enhanced (v2) | Linear Regression | 0.6529 |
| Enhanced (v2) | Random Forest | 0.6124 |

The enhanced version's more modest, realistic R² reflects genuine real-world housing data complexity, rather than an idealized dataset — Linear Regression outperformed Random Forest, suggesting the underlying relationships are largely additive/linear.

## Key Insight — Feature Importance (Enhanced Version)

Bathrooms, air conditioning, hot water heating, and preferred location had the strongest positive impact on price. Interestingly, raw area (sq ft) had a smaller individual effect, likely due to correlation with other features like number of stories and bedrooms.

## How to Run

```bash
# 1. Preprocess data
python preprocessing/preprocess_v2.py

# 2. Train and compare models
python training/train_v2.py

# 3. Generate feature importance chart
python training/feature_importance.py

# 4. Launch the web app
python deployment/app_v2.py
```

Then open **http://127.0.0.1:5000** in your browser to use the prediction form.

## Tech Stack

- Python, pandas, scikit-learn, joblib
- Flask (web deployment)
- matplotlib (visualization)

## Author

Bhavya — Computer Science Engineering student, Vignan University
