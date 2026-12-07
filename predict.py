"""
Customer Churn Prediction
-------------------------
Scores new customers with the trained model and writes a ranked list to
predictions/churn_predictions.csv (highest risk first).

Needs these files in the same folder / working directory:
    feature_engineering.py, clean_churn_data.py
    models/feature_pipeline.pkl, models/churn_model.pkl

Usage:
    python predict.py -i new_customers.csv
    python predict.py -i new_customers.csv -o predictions/may_scores.csv --high 0.8
    python predict.py --json '{"gender":"Male","SeniorCitizen":0, ... }'   # one customer

The input CSV needs the same columns as churn_clean.csv (before feature
engineering). A customerID column is optional and is kept in the output.
A Churn column, if present, is ignored.

Rows with missing values in required columns are not scored; they are saved to
<output>_skipped.csv so you can fix them and run again.

Note: the model was trained with churners weighted up, so probabilities run
higher than real churn rates. Use them to RANK customers, not as literal
percentages.

Requires: numpy, pandas, scikit-learn, joblib (xgboost if the model is XGBoost)
"""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from cleaning import (
    ID_COLS,
    TARGET,
    fix_invalid_values,
    fix_types,
    standardize_categories,
    strip_text,
)
from feature_engineering import add_features

PIPELINE_PATH = Path("models/feature_pipeline.pkl")
MODEL_PATH = Path("models/churn_model.pkl")
OUTPUT_PATH = Path("predictions/churn_predictions.csv")


def load_artifacts():
    for path in (PIPELINE_PATH, MODEL_PATH):
        if not path.exists():
            raise SystemExit(f"Missing {path}. Run feature_engineering.py and train_model.py first.")
    return joblib.load(PIPELINE_PATH), joblib.load(MODEL_PATH)


def required_columns(fp):
    """Raw columns the user must supply (pipeline inputs minus engineered ones)."""
    pipeline_inputs = fp["numeric_cols"] + fp["categorical_cols"]
    return [c for c in pipeline_inputs if c not in fp["new_features"]]


def prepare(df, fp):
    """Light cleaning, then feature engineering. Returns (features, mask of scorable rows)."""
    df = df.drop(columns=[TARGET], errors="ignore")
    df = strip_text(df)
    df = fix_types(df)
    df = fix_invalid_values(df)
    df = standardize_categories(df)

    # Rebuild a missing TotalCharges from MonthlyCharges * tenure
    if {"TotalCharges", "MonthlyCharges", "tenure"} <= set(df.columns):
        gap = df["TotalCharges"].isna()
        df.loc[gap, "TotalCharges"] = df.loc[gap, "MonthlyCharges"] * df.loc[gap, "tenure"]

    needed = required_columns(fp)
    missing_cols = [c for c in needed if c not in df.columns]
    if missing_cols:
        raise SystemExit(f"Input is missing required columns: {', '.join(missing_cols)}")

    ok = ~df[needed].isna().any(axis=1)
    return add_features(df[ok]), ok


def risk_tier(proba, threshold, high):
    if proba >= high:
        return "High"
    if proba >= threshold:
        return "Medium"
    return "Low"


def score(df_raw, fp, mb, high):
    df_raw = df_raw.reset_index(drop=True)
    ids = df_raw[[c for c in ID_COLS if c in df_raw.columns]].copy()
    feats, ok = prepare(df_raw.drop(columns=ID_COLS, errors="ignore"), fp)
    skipped = df_raw[~ok]
    df_raw, ids = df_raw[ok], ids[ok]

    X = fp["pipeline"].transform(feats)
    proba = mb["model"].predict_proba(X)[:, 1]
    threshold = mb["threshold"]

    out = ids.reset_index(drop=True)
    out["churn_probability"] = proba.round(4)
    out["predicted_churn"] = ["Yes" if p >= threshold else "No" for p in proba]
    out["risk_tier"] = [risk_tier(p, threshold, high) for p in proba]

    inputs = df_raw.drop(columns=ID_COLS + [TARGET], errors="ignore").reset_index(drop=True)
    out = pd.concat([out, inputs], axis=1)
    out = out.sort_values("churn_probability", ascending=False).reset_index(drop=True)
    return out, skipped


def main():
    p = argparse.ArgumentParser(description="Score customers for churn risk.")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("-i", "--input", help="CSV of customers to score")
    src.add_argument("--json", help="one customer as a JSON object")
    p.add_argument("-o", "--output", default=str(OUTPUT_PATH), help="where to save scores")
    p.add_argument("--high", type=float, default=0.75, help="probability at or above which risk is High")
    args = p.parse_args()

    fp, mb = load_artifacts()
    if args.json:
        df = pd.DataFrame([json.loads(args.json)])
    else:
        df = pd.read_csv(args.input)

    result, skipped = score(df, fp, mb, args.high)
    if result.empty:
        raise SystemExit("No rows could be scored: every row has missing values in required columns.")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(out_path, index=False)
    if len(skipped):
        skipped_path = out_path.with_name(out_path.stem + "_skipped.csv")
        skipped.to_csv(skipped_path, index=False)
        print(f"Skipped {len(skipped):,} row(s) with missing values -> {skipped_path}")

    n = len(result)
    flagged = (result["predicted_churn"] == "Yes").sum()
    tiers = result["risk_tier"].value_counts()
    print(f"Scored {n:,} customers | decision threshold {mb['threshold']:.2f}")
    print(f"Flagged as likely to churn: {flagged:,} ({flagged / n:.1%})")
    print("Risk tiers: " + ", ".join(f"{t} {tiers.get(t, 0):,}" for t in ["High", "Medium", "Low"]))
    print("\nTop 5 highest-risk customers:")
    cols = [c for c in ID_COLS if c in result.columns] + ["churn_probability", "risk_tier"]
    print(result[cols].head(5).to_string(index=False))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()