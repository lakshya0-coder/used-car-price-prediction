"""End-to-end Used Car Price Prediction pipeline.

Loads the CarDekho dataset (`car data.csv`), performs data cleaning,
engineers domain features (`Brand`, `Car_Age`, `KM_per_Year`), generates
exploratory and evaluation plots in `images/`, trains Linear Regression,
Random Forest, and XGBoost pipelines, and saves the best model.
"""

from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

CURRENT_YEAR = 2026

MARUTI_MODELS = {
    "800", "alto 800", "alto k10", "baleno", "ciaz", "dzire", "ertiga",
    "ignis", "omni", "ritz", "s cross", "swift", "sx4", "vitara brezza", "wagon r",
}
HYUNDAI_MODELS = {
    "creta", "elantra", "eon", "grand i10", "i10", "i20", "verna", "xcent",
}
HONDA_MODELS = {"amaze", "brio", "city", "jazz", "activa 3g", "activa 4g"}
TOYOTA_MODELS = {
    "camry", "corolla", "corolla altis", "etios cross", "etios g",
    "etios gd", "etios liva", "fortuner", "innova", "land cruiser",
}
UPPERCASE_BRANDS = {"tvs", "ktm", "um"}


def extract_brand(car_name: str) -> str:
    """Map raw `Car_Name` strings to standardized manufacturer brands."""
    normalized = car_name.strip().lower()
    if normalized in MARUTI_MODELS:
        return "Maruti Suzuki"
    if normalized in HYUNDAI_MODELS:
        return "Hyundai"
    if normalized in HONDA_MODELS or normalized.startswith("honda"):
        return "Honda"
    if normalized in TOYOTA_MODELS:
        return "Toyota"
    if normalized.startswith("hero honda"):
        return "Hero Honda"
    if normalized.startswith("royal enfield"):
        return "Royal Enfield"
    first_token = car_name.strip().split()[0]
    if first_token.lower() in UPPERCASE_BRANDS:
        return first_token.upper()
    return first_token.title()


def load_and_clean_data(csv_path: Path) -> pd.DataFrame:
    """Load CSV, filter invalid zero/negative price or km rows, handle nulls, and deduplicate."""
    df = pd.read_csv(csv_path)

    # Remove invalid records where price or mileage is <= 0
    df = df[(df["Selling_Price"] > 0) & (df["Kms_Driven"] > 0)].copy()

    # Fill any missing values contextually (numeric -> median, categorical -> mode)
    for col in df.select_dtypes(include=[np.number]).columns:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].median())
    for col in df.select_dtypes(include=["object", "string"]).columns:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].mode()[0])

    df = df.drop_duplicates().reset_index(drop=True)
    return df


def engineer_features(df: pd.DataFrame, reference_year: int = CURRENT_YEAR) -> pd.DataFrame:
    """Add `Brand`, `Car_Age`, and `KM_per_Year` features."""
    featured = df.copy()
    featured["Brand"] = featured["Car_Name"].apply(extract_brand)
    featured["Car_Age"] = reference_year - featured["Year"]
    featured["KM_per_Year"] = featured["Kms_Driven"] / featured["Car_Age"].clip(lower=1)
    return featured


def generate_eda_plots(df: pd.DataFrame, images_dir: Path) -> None:
    """Generate and save the three core EDA visualizations."""
    images_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="Set2")

    # Graph 1: Diesel vs Petrol Cars - Which is more expensive?
    fuel_df = df[df["Fuel_Type"].isin(["Diesel", "Petrol"])]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    fuel_means = fuel_df.groupby("Fuel_Type")["Selling_Price"].mean().sort_values(ascending=False)
    sns.barplot(x=fuel_means.index, y=fuel_means.values, hue=fuel_means.index, legend=False, ax=axes[0], palette=["#2b5c8f", "#e07a5f"])
    for idx, val in enumerate(fuel_means.values):
        axes[0].text(idx, val + 0.2, f"₹{val:.2f} L", ha="center", fontweight="bold")
    axes[0].set_title("Average Selling Price: Diesel vs Petrol", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Fuel Type")
    axes[0].set_ylabel("Average Selling Price (Lakhs)")

    sns.boxplot(data=fuel_df, x="Fuel_Type", y="Selling_Price", hue="Fuel_Type", legend=False, ax=axes[1], palette=["#e07a5f", "#2b5c8f"])
    axes[1].set_title("Price Distribution: Diesel vs Petrol", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Fuel Type")
    axes[1].set_ylabel("Selling Price (Lakhs)")

    plt.tight_layout()
    plt.savefig(images_dir / "graph1_fuel_vs_price.png", dpi=150)
    plt.close()

    # Graph 2: Car Age vs Price - As age increases, price decreases
    plt.figure(figsize=(9, 5))
    sns.regplot(
        data=df,
        x="Car_Age",
        y="Selling_Price",
        scatter_kws={"alpha": 0.6, "color": "#2b5c8f"},
        line_kws={"color": "#d62828", "linewidth": 2},
    )
    plt.title("Car Age vs Selling Price (Depreciation Trend)", fontsize=13, fontweight="bold")
    plt.xlabel("Car Age (Years, relative to 2026)")
    plt.ylabel("Selling Price (Lakhs)")
    plt.tight_layout()
    plt.savefig(images_dir / "graph2_age_vs_price.png", dpi=150)
    plt.close()

    # Graph 3: Top 5 Brands with Highest Average Price
    top5_brands = (
        df.groupby("Brand")["Selling_Price"]
        .mean()
        .sort_values(ascending=False)
        .head(5)
    )
    plt.figure(figsize=(9, 5))
    sns.barplot(x=top5_brands.values, y=top5_brands.index, hue=top5_brands.index, legend=False, palette="viridis")
    for idx, val in enumerate(top5_brands.values):
        plt.text(val + 0.15, idx, f"₹{val:.2f} L", va="center", fontweight="bold")
    plt.title("Top 5 Brands with Highest Average Selling Price", fontsize=13, fontweight="bold")
    plt.xlabel("Average Selling Price (Lakhs)")
    plt.ylabel("Brand")
    plt.xlim(0, top5_brands.max() * 1.18)
    plt.tight_layout()
    plt.savefig(images_dir / "graph3_top5_brands.png", dpi=150)
    plt.close()


def build_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    """Build leakage-free preprocessing transformer."""
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=5)),
    ])
    return ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols),
    ])


def train_and_evaluate(df: pd.DataFrame, images_dir: Path, models_dir: Path) -> pd.DataFrame:
    """Split data, train 3 models, evaluate metrics, and save comparison plots & best model."""
    feature_cols = [
        "Brand", "Present_Price", "Kms_Driven", "Fuel_Type",
        "Seller_Type", "Transmission", "Owner", "Car_Age", "KM_per_Year",
    ]
    num_cols = ["Present_Price", "Kms_Driven", "Owner", "Car_Age", "KM_per_Year"]
    cat_cols = ["Brand", "Fuel_Type", "Seller_Type", "Transmission"]

    X = df[feature_cols]
    y = df["Selling_Price"]

    # Stratified split on target quintiles so high-value cars are balanced across train/test
    price_bins = pd.qcut(y, q=5, labels=False)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=price_bins
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42),
        "XGBoost": XGBRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
        ),
    }

    results = []
    fitted_pipelines = {}

    for name, estimator in models.items():
        pipe = Pipeline([
            ("preprocessor", build_preprocessor(num_cols, cat_cols)),
            ("model", estimator),
        ])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)

        test_rmse = root_mean_squared_error(y_test, preds)
        test_mae = mean_absolute_error(y_test, preds)
        test_r2 = r2_score(y_test, preds)
        cv_rmse = -cross_val_score(
            pipe, X_train, y_train, cv=5, scoring="neg_root_mean_squared_error"
        ).mean()

        results.append({
            "Model": name,
            "Test_RMSE_Lakh": round(test_rmse, 3),
            "Test_MAE_Lakh": round(test_mae, 3),
            "Test_R2": round(test_r2, 4),
            "CV_5Fold_RMSE_Lakh": round(cv_rmse, 3),
        })
        fitted_pipelines[name] = (pipe, preds)

    results_df = pd.DataFrame(results).sort_values("Test_RMSE_Lakh")

    # Save model comparison & XGBoost actual vs predicted plot
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    sns.barplot(
        data=results_df,
        x="Model",
        y="Test_RMSE_Lakh",
        hue="Model",
        legend=False,
        ax=axes[0],
        palette="coolwarm_r",
    )
    for idx, val in enumerate(results_df["Test_RMSE_Lakh"]):
        axes[0].text(idx, val + 0.05, f"{val:.2f} L", ha="center", fontweight="bold")
    axes[0].set_title("Model Comparison (Lower RMSE is Better)", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("Test RMSE (Lakhs)")
    axes[0].set_xlabel("")

    xgb_preds = fitted_pipelines["XGBoost"][1]
    axes[1].scatter(y_test, xgb_preds, alpha=0.7, color="#2b5c8f")
    max_val = max(y_test.max(), xgb_preds.max())
    axes[1].plot([0, max_val], [0, max_val], "r--", linewidth=2, label="Perfect Prediction")
    axes[1].set_title("XGBoost: Actual vs Predicted Price", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Actual Selling Price (Lakhs)")
    axes[1].set_ylabel("Predicted Selling Price (Lakhs)")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(images_dir / "model_comparison.png", dpi=150)
    plt.close()

    # Save best model (XGBoost)
    models_dir.mkdir(parents=True, exist_ok=True)
    best_pipe = fitted_pipelines["XGBoost"][0]
    joblib.dump(best_pipe, models_dir / "xgboost_car_price_model.joblib")

    return results_df


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    df_clean = load_and_clean_data(root / "car data.csv")
    df_feat = engineer_features(df_clean)

    images_dir = root / "images"
    models_dir = root / "models"

    generate_eda_plots(df_feat, images_dir)
    results_df = train_and_evaluate(df_feat, images_dir, models_dir)
    print("\n=== Model Evaluation Summary ===")
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()
