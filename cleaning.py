"""
Customer Churn Data Cleaning
----------------------------
Cleans the CSV produced by generate_churn_data.py (also works on the
real Telco Customer Churn dataset).

Usage:
    python clean_churn_data.py                                   # churn_data.csv -> churn_clean.csv
    python clean_churn_data.py -i raw.csv -o clean.csv
    python clean_churn_data.py --cap-outliers                    # winsorize numeric outliers

Requires: numpy, pandas
"""

import argparse

import numpy as np
import pandas as pd

ID_COLS = ["customerID"]
NUMERIC_COLS = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "SupportTickets",
    "LatePayments",
    "AvgMonthlyUsageGB",
]
ADDON_COLS = [
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]
TARGET = "Churn"


def text_cols(df):
    """Non-numeric columns (works across pandas 2 and 3)."""
    return [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]


def load(path):
    df = pd.read_csv(path)
    print(f"[load] {df.shape[0]:,} rows x {df.shape[1]} columns")
    return df


def report_missing(df, label):
    miss = df.isna().sum()
    miss = miss[miss > 0]
    if miss.empty:
        print(f"[{label}] no missing values")
    else:
        print(f"[{label}] missing values:\n{miss.to_string()}")


def strip_text(df):
    """Trim whitespace in text columns; turn blank strings into NaN."""
    for col in text_cols(df):
        df[col] = df[col].astype(str).str.strip().replace({"": np.nan, "nan": np.nan})
    return df


def fix_types(df):
    """Force numeric columns to numeric (blank/odd strings become NaN)."""
    for col in NUMERIC_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def drop_duplicates(df):
    before = len(df)
    df = df.drop_duplicates()
    if ID_COLS[0] in df.columns:
        df = df.drop_duplicates(subset=ID_COLS[0])
    print(f"[duplicates] removed {before - len(df)} rows")
    return df


def fix_invalid_values(df):
    """Negative charges/tenure are impossible; treat them as missing."""
    for col in NUMERIC_COLS:
        if col in df.columns:
            bad = df[col] < 0
            if bad.any():
                print(f"[invalid] {bad.sum()} negative values in {col} -> NaN")
                df.loc[bad, col] = np.nan
    return df


def impute(df):
    # TotalCharges is roughly MonthlyCharges * tenure, so rebuild it first
    if {"TotalCharges", "MonthlyCharges", "tenure"} <= set(df.columns):
        rebuild = df["TotalCharges"].isna() & df["MonthlyCharges"].notna()
        df.loc[rebuild, "TotalCharges"] = (
            df.loc[rebuild, "MonthlyCharges"] * df.loc[rebuild, "tenure"]
        )

    # Remaining numeric gaps -> median
    for col in NUMERIC_COLS:
        if col in df.columns and df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    # Categorical gaps -> mode (target rows with no label are dropped instead)
    if TARGET in df.columns:
        n = df[TARGET].isna().sum()
        if n:
            print(f"[impute] dropping {n} rows with missing {TARGET}")
            df = df.dropna(subset=[TARGET])

    cat_cols = [c for c in text_cols(df) if c not in ID_COLS + [TARGET]]
    for col in cat_cols:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].mode()[0])
    return df


def standardize_categories(df):
    """'No internet service' / 'No phone service' carry the same info as 'No'."""
    for col in ADDON_COLS:
        if col in df.columns:
            df[col] = df[col].replace({"No internet service": "No", "No phone service": "No"})
    return df


def cap_outliers(df, k=1.5):
    """Winsorize numeric columns to the IQR fences."""
    for col in ["MonthlyCharges", "TotalCharges", "AvgMonthlyUsageGB"]:
        if col in df.columns:
            q1, q3 = df[col].quantile([0.25, 0.75])
            lo, hi = q1 - k * (q3 - q1), q3 + k * (q3 - q1)
            n = ((df[col] < lo) | (df[col] > hi)).sum()
            df[col] = df[col].clip(lo, hi)
            print(f"[outliers] capped {n} values in {col}")
    return df


def encode_target(df):
    if TARGET in df.columns:
        df[TARGET] = df[TARGET].map({"Yes": 1, "No": 0}).astype(int)
    return df


def clean(df, cap=False):
    report_missing(df, "before")
    df = strip_text(df)
    df = fix_types(df)
    df = drop_duplicates(df)
    df = fix_invalid_values(df)
    df = impute(df)
    df = standardize_categories(df)
    if cap:
        df = cap_outliers(df)
    df = encode_target(df)
    df = df.drop(columns=[c for c in ID_COLS if c in df.columns])
    report_missing(df, "after")
    return df.reset_index(drop=True)


def main():
    p = argparse.ArgumentParser(description="Clean customer churn data.")
    p.add_argument("-i", "--input", default="data/churn_data.csv", help="raw CSV")
    p.add_argument("-o", "--output", default="data/churn_clean.csv", help="cleaned CSV")
    p.add_argument("--cap-outliers", action="store_true", help="winsorize numeric outliers")
    args = p.parse_args()

    df = clean(load(args.input), cap=args.cap_outliers)
    df.to_csv(args.output, index=False)

    print(f"\nSaved {len(df):,} rows x {df.shape[1]} columns to {args.output}")
    print(f"Churn rate: {df[TARGET].mean():.1%}")


if __name__ == "__main__":
    main()