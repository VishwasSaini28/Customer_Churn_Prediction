"""
Customer Churn Feature Engineering
----------------------------------
Reads the cleaned data (churn_clean.csv from clean_churn_data.py), adds new
features, and saves:

    data/churn_features.csv          engineered dataset (readable, with Churn target)
    models/feature_pipeline.pkl      fitted preprocessing pipeline + metadata

The pipeline (one-hot encoding + scaling) is fitted on the TRAIN split only,
so no information from the test split leaks into it.

Usage:
    python feature_engineering.py
    python feature_engineering.py -i data\churn_clean.csv --test-size 0.2 --seed 42

Reuse at prediction time:
    import joblib
    from feature_engineering import add_features
    bundle = joblib.load("models/feature_pipeline.pkl")
    X_new = bundle["pipeline"].transform(add_features(new_df))

Requires: numpy, pandas, scikit-learn, joblib
"""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "Churn"
DATA_DIR = Path("data")
MODEL_DIR = Path("models")

SERVICE_COLS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]


def add_features(df):
    """Create new columns. Stateless, so it is safe to apply to any new data."""
    df = df.copy()
    tenure = df["tenure"]

    # How many add-on services the customer has (more services = more locked in)
    present = [c for c in SERVICE_COLS if c in df.columns]
    df["NumServices"] = (df[present] == "Yes").sum(axis=1)

    # Pricing relative to time as a customer
    df["AvgChargePerMonth"] = (df["TotalCharges"] / tenure.clip(lower=1)).round(2)
    df["ChargeTenureRatio"] = (df["MonthlyCharges"] / (tenure + 1)).round(3)
    df["ChargeVsAvg"] = (df["MonthlyCharges"] - df["AvgChargePerMonth"]).round(2)

    # Non-linear tenure effect: churn is highest in the first year
    df["TenureGroup"] = pd.cut(
        tenure,
        bins=[-1, 12, 24, 48, np.inf],
        labels=["0-12", "13-24", "25-48", "49+"],
    ).astype(str)

    # Protective and risky combinations
    df["HasSupportBundle"] = (
        (df["OnlineSecurity"] == "Yes") & (df["TechSupport"] == "Yes")
    ).astype(int)
    df["IsMonthToMonthFiber"] = (
        (df["Contract"] == "Month-to-month") & (df["InternetService"] == "Fiber optic")
    ).astype(int)
    df["AutoPay"] = df["PaymentMethod"].str.contains("automatic", case=False).astype(int)
    df["FamilyFlag"] = ((df["Partner"] == "Yes") | (df["Dependents"] == "Yes")).astype(int)

    # Behavior relative to tenure (only if those columns exist)
    if "SupportTickets" in df.columns:
        df["TicketsPerMonth"] = (df["SupportTickets"] / (tenure + 1)).round(3)
    if "LatePayments" in df.columns:
        df["LatePaymentRate"] = (df["LatePayments"] / (tenure + 1)).round(3)

    # Log transform for the skewed column
    df["LogTotalCharges"] = np.log1p(df["TotalCharges"]).round(4)

    return df


def build_pipeline(df):
    """One-hot encode text columns and scale numeric ones."""
    features = df.drop(columns=[TARGET])
    cat_cols = [c for c in features.columns if not pd.api.types.is_numeric_dtype(features[c])]
    num_cols = [c for c in features.columns if c not in cat_cols]

    pipeline = ColumnTransformer(
        [
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )
    return pipeline, num_cols, cat_cols


def main():
    p = argparse.ArgumentParser(description="Engineer features for churn data.")
    p.add_argument("-i", "--input", default="data\churn_clean.csv", help="cleaned CSV")
    p.add_argument("--test-size", type=float, default=0.2, help="test split share")
    p.add_argument("--seed", type=int, default=42, help="random seed")
    args = p.parse_args()

    DATA_DIR.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)

    df = pd.read_csv(args.input)
    print(f"[load] {df.shape[0]:,} rows x {df.shape[1]} columns")

    df = add_features(df)
    new_cols = [c for c in df.columns if c not in pd.read_csv(args.input, nrows=0).columns]
    print(f"[features] added {len(new_cols)}: {', '.join(new_cols)}")

    # Save the engineered dataset (human-readable, target kept)
    csv_path = DATA_DIR / "churn_features.csv"
    df.to_csv(csv_path, index=False)

    # Fit the pipeline on the train split only to avoid leakage
    train_df, _ = train_test_split(
        df, test_size=args.test_size, stratify=df[TARGET], random_state=args.seed
    )
    pipeline, num_cols, cat_cols = build_pipeline(df)
    pipeline.fit(train_df.drop(columns=[TARGET]))
    feature_names = list(pipeline.get_feature_names_out())

    bundle = {
        "pipeline": pipeline,
        "numeric_cols": num_cols,
        "categorical_cols": cat_cols,
        "feature_names": feature_names,
        "target": TARGET,
        "new_features": new_cols,
        "test_size": args.test_size,
        "seed": args.seed,
    }
    pkl_path = MODEL_DIR / "feature_pipeline.pkl"
    joblib.dump(bundle, pkl_path)

    print(f"\nSaved {csv_path}  ({df.shape[0]:,} rows x {df.shape[1]} columns)")
    print(f"Saved {pkl_path}  ({len(feature_names)} model input features after encoding)")


if __name__ == "__main__":
    main()
