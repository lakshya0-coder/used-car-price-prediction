# Used Car Price Prediction

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/lakshya0-coder/used-car-price-prediction/blob/main/used_car_price_prediction.ipynb)

> **One-Line Interview Summary:**
> *"I built a model that predicts the fair price of a used car based on its Brand, Year, KM driven, Fuel type, and Owner count."*

---

## Overview

This project builds an end-to-end machine learning regression pipeline on the **CarDekho Used Car Dataset** (`car data.csv`, 301 records) to estimate fair resale prices in **Lakhs (INR)**.

### Key Steps Implemented
1. **Data Cleaning**
   - Filtered invalid records with `Selling_Price <= 0` or `Kms_Driven <= 0`
   - Verified/handled missing values (median/mode imputation in pipeline)
   - Removed 2 exact duplicate rows (`301` → `299` unique vehicles)
2. **Feature Engineering**
   - `Brand` — Extracted standardized manufacturer names from `Car_Name`
   - `Car_Age = 2026 - Year` — Vehicle age in years
   - `KM_per_Year = Kms_Driven / Car_Age` — Annual usage intensity
3. **Leakage-Free Preprocessing & Validation**
   - Stratified 80/20 train/test split on `Selling_Price` quintiles **before** fitting scalers or encoders
   - `ColumnTransformer` with `StandardScaler` + `OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=5)`
   - Evaluated with 5-Fold Cross-Validation + held-out test set

---

## Exploratory Data Analysis

### 1. Diesel vs Petrol Cars — Which is More Expensive?
![Diesel vs Petrol Price Comparison](images/graph1_fuel_vs_price.png)

### 2. Car Age vs Selling Price (Depreciation Trend)
![Car Age vs Selling Price](images/graph2_age_vs_price.png)

### 3. Top 5 Brands with Highest Average Price
![Top 5 Brands by Average Price](images/graph3_top5_brands.png)

---

## Model Performance

| Model | Test RMSE (Lakh) | Test MAE (Lakh) | Test R² | 5-Fold CV RMSE (Lakh) |
| :--- | :---: | :---: | :---: | :---: |
| **XGBoost (Best)** | **1.266** | **0.582** | **0.8932** | **1.252** |
| Linear Regression (Baseline) | 1.878 | 1.301 | 0.7651 | 2.295 |
| Random Forest | 1.999 | 0.835 | 0.7338 | 1.595 |

> *"My XGBoost model gave an RMSE of ~1.27 Lakh (MAE ~0.58 Lakh, R² = 0.89), which means my prediction is off by only ~1.27 Lakh on average — a 32.6% RMSE reduction compared to the Linear Regression baseline."*

![Model Comparison and XGBoost Actual vs Predicted](images/model_comparison.png)

---

## Project Structure

```text
├── car data.csv                      # CarDekho used car dataset (301 rows)
├── used_car_price_prediction.ipynb   # Google Colab-ready notebook with full analysis
├── src/
│   └── train.py                      # End-to-end training, plotting & model export script
├── images/                           # Generated EDA & model evaluation charts
├── requirements.txt                  # Python dependencies
└── README.md
```

---

## Quickstart

### Option 1: Run in Google Colab (Zero Setup)
Click the **Open in Colab** badge at the top of this README and run all cells. The notebook automatically loads `car data.csv` from this repository.

### Option 2: Run Locally
```bash
git clone https://github.com/lakshya0-coder/used-car-price-prediction.git
cd used-car-price-prediction
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python src/train.py
```
