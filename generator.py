"""
Synthetic Customer Churn Data Generator
---------------------------------------
Creates a Telco-style customer churn dataset where churn depends on the
features through a logistic model, so a classifier has real signal to learn.

Usage:
    python generate_churn_data.py                       # 7,000 rows -> churn_data.csv
    python generate_churn_data.py -n 20000 -o big.csv   # custom size / filename
    python generate_churn_data.py --churn-rate 0.15 --seed 7 --missing 0.01

Requires: numpy, pandas
"""

import argparse

import numpy as np
import pandas as pd


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def generate_churn_data(n=7000, churn_rate=0.26, seed=42, missing_frac=0.0):
    rng = np.random.default_rng(seed)

    # ---------- Demographics ----------
    gender = rng.choice(["Male", "Female"], n)
    senior = rng.binomial(1, 0.16, n)
    partner = rng.choice(["Yes", "No"], n, p=[0.48, 0.52])
    dependents = np.where(
        partner == "Yes",
        rng.choice(["Yes", "No"], n, p=[0.40, 0.60]),
        rng.choice(["Yes", "No"], n, p=[0.10, 0.90]),
    )

    # ---------- Account info ----------
    contract = rng.choice(
        ["Month-to-month", "One year", "Two year"], n, p=[0.55, 0.21, 0.24]
    )
    # Longer contracts -> longer tenure on average
    tenure_scale = np.select(
        [contract == "Month-to-month", contract == "One year"], [16, 35], default=50
    )
    tenure = np.clip(rng.gamma(2.0, tenure_scale / 2.0), 1, 72).astype(int)

    paperless = rng.choice(["Yes", "No"], n, p=[0.59, 0.41])
    payment_method = rng.choice(
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ],
        n,
        p=[0.34, 0.23, 0.22, 0.21],
    )

    # ---------- Services ----------
    phone = rng.choice(["Yes", "No"], n, p=[0.90, 0.10])
    multiple_lines = np.where(
        phone == "No",
        "No phone service",
        rng.choice(["Yes", "No"], n, p=[0.42, 0.58]),
    )
    internet = rng.choice(["DSL", "Fiber optic", "No"], n, p=[0.34, 0.44, 0.22])
    no_net = internet == "No"

    def addon(p_yes):
        vals = rng.choice(["Yes", "No"], n, p=[p_yes, 1 - p_yes])
        return np.where(no_net, "No internet service", vals)

    online_security = addon(0.29)
    online_backup = addon(0.34)
    device_protection = addon(0.34)
    tech_support = addon(0.29)
    streaming_tv = addon(0.38)
    streaming_movies = addon(0.39)

    # ---------- Charges ----------
    base = np.select([internet == "DSL", internet == "Fiber optic"], [45, 80], default=20)
    extras = (
        5 * (phone == "Yes")
        + 5 * (multiple_lines == "Yes")
        + 5 * (online_security == "Yes")
        + 5 * (online_backup == "Yes")
        + 5 * (device_protection == "Yes")
        + 5 * (tech_support == "Yes")
        + 10 * (streaming_tv == "Yes")
        + 10 * (streaming_movies == "Yes")
    )
    monthly = np.round(np.clip(base + extras + rng.normal(0, 4, n), 18.25, 120), 2)
    total = np.round(monthly * tenure * rng.uniform(0.95, 1.05, n), 2)

    # ---------- Behavioral features ----------
    support_tickets = rng.poisson(0.6 + 0.4 * (internet == "Fiber optic"), n)
    late_payments = rng.poisson(0.3 + 0.5 * (payment_method == "Electronic check"), n)
    usage_gb = np.round(
        np.clip(
            rng.normal(30, 12, n)
            + 15 * (internet == "Fiber optic")
            - 25 * no_net,
            0,
            None,
        ),
        1,
    )

    # ---------- Churn probability (logistic model) ----------
    z = (
        -0.045 * tenure
        + 0.012 * (monthly - 65)
        + 1.10 * (contract == "Month-to-month")
        - 0.90 * (contract == "Two year")
        + 0.50 * (internet == "Fiber optic")
        + 0.45 * (payment_method == "Electronic check")
        + 0.25 * (paperless == "Yes")
        + 0.30 * senior
        - 0.35 * (online_security == "Yes")
        - 0.35 * (tech_support == "Yes")
        - 0.20 * (partner == "Yes")
        - 0.20 * (dependents == "Yes")
        + 0.20 * support_tickets
        + 0.25 * late_payments
        + rng.normal(0, 0.5, n)  # unexplained noise
    )

    # Calibrate the intercept by bisection so the overall churn rate hits target
    lo, hi = -10.0, 10.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if sigmoid(z + mid).mean() < churn_rate:
            lo = mid
        else:
            hi = mid
    prob = sigmoid(z + (lo + hi) / 2)
    churn = np.where(rng.random(n) < prob, "Yes", "No")

    df = pd.DataFrame(
        {
            "customerID": [f"{rng.integers(1000, 9999)}-{i:05d}" for i in range(n)],
            "gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone,
            "MultipleLines": multiple_lines,
            "InternetService": internet,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment_method,
            "MonthlyCharges": monthly,
            "TotalCharges": total,
            "SupportTickets": support_tickets,
            "LatePayments": late_payments,
            "AvgMonthlyUsageGB": usage_gb,
            "Churn": churn,
        }
    )

    # ---------- Optional missing values (for practicing imputation) ----------
    if missing_frac > 0:
        for col in ["TotalCharges", "MonthlyCharges", "AvgMonthlyUsageGB"]:
            mask = rng.random(n) < missing_frac
            df.loc[mask, col] = np.nan

    return df


def main():
    p = argparse.ArgumentParser(description="Generate synthetic customer churn data.")
    p.add_argument("-n", "--rows", type=int, default=7000, help="number of customers")
    p.add_argument("-o", "--output", default="data/churn_data.csv", help="output CSV path")
    p.add_argument("--churn-rate", type=float, default=0.26, help="target churn share (0-1)")
    p.add_argument("--seed", type=int, default=42, help="random seed")
    p.add_argument("--missing", type=float, default=0.0, help="fraction of missing values in some numeric columns")
    args = p.parse_args()

    df = generate_churn_data(args.rows, args.churn_rate, args.seed, args.missing)
    df.to_csv(args.output, index=False)

    print(f"Saved {len(df):,} rows x {df.shape[1]} columns to {args.output}")
    print(f"Churn rate: {(df['Churn'] == 'Yes').mean():.1%}")
    print(df.head())


if __name__ == "__main__":
    main()
