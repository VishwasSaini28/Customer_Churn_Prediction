"""
Customer Churn Model Training
-----------------------------
Trains a gradient-boosted tree model (XGBoost) on data/churn_features.csv
using the pipeline saved by feature_engineering.py.

Boosting has no "epochs": it adds trees round by round, and early stopping
on a validation set picks the right number of rounds automatically.

Outputs:
    models/churn_model.pkl     trained model + decision threshold + metadata
    models/metrics.json        test-set metrics

Usage:
    python train_model.py
    python train_model.py --seed 42 --test-size 0.2      # keep same as feature_engineering.py

If xgboost is not installed, it falls back to scikit-learn's
HistGradientBoostingClassifier (same idea, slightly different params).

Requires: numpy, pandas, scikit-learn, joblib, xgboost (optional)
"""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

try:
    from xgboost import XGBClassifier

    HAS_XGB = True
except ImportError:
    HAS_XGB = False

DATA_PATH = Path("data/churn_features.csv")
PIPELINE_PATH = Path("models/feature_pipeline.pkl")
MODEL_PATH = Path("models/churn_model.pkl")
METRICS_PATH = Path("models/metrics.json")


def build_model(y_train, seed):
    """Create the classifier, weighting churners to handle class imbalance."""
    if HAS_XGB:
        pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
        return XGBClassifier(
            n_estimators=1000,          # upper limit; early stopping decides the real number
            learning_rate=0.05,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=3,
            scale_pos_weight=pos_weight,
            eval_metric="auc",
            early_stopping_rounds=50,
            random_state=seed,
            n_jobs=-1,
        ), "xgboost"

    return HistGradientBoostingClassifier(
        max_iter=1000,
        learning_rate=0.05,
        max_depth=4,
        class_weight="balanced",
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=50,
        random_state=seed,
    ), "sklearn_hist_gradient_boosting"


def evaluate(y_true, proba, threshold):
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    return {
        "threshold": round(float(threshold), 3),
        "accuracy": round(accuracy_score(y_true, pred), 4),
        "precision": round(precision_score(y_true, pred, zero_division=0), 4),
        "recall": round(recall_score(y_true, pred), 4),
        "f1": round(f1_score(y_true, pred), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def best_f1_threshold(y_true, proba):
    prec, rec, thr = precision_recall_curve(y_true, proba)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-9, None)
    return float(thr[np.argmax(f1)])


def main():
    p = argparse.ArgumentParser(description="Train churn model.")
    p.add_argument("--test-size", type=float, default=0.2, help="must match feature_engineering.py")
    p.add_argument("--seed", type=int, default=42, help="must match feature_engineering.py")
    args = p.parse_args()

    df = pd.read_csv(DATA_PATH)
    bundle = joblib.load(PIPELINE_PATH)
    pipeline, target = bundle["pipeline"], bundle["target"]

    # Same split call as feature_engineering.py -> the pipeline never saw the test rows
    train_df, test_df = train_test_split(
        df, test_size=args.test_size, stratify=df[target], random_state=args.seed
    )
    # Carve a validation set out of train for early stopping and threshold tuning
    train_df, val_df = train_test_split(
        train_df, test_size=0.15, stratify=train_df[target], random_state=args.seed
    )

    def prep(frame):
        return pipeline.transform(frame.drop(columns=[target])), frame[target].to_numpy()

    X_train, y_train = prep(train_df)
    X_val, y_val = prep(val_df)
    X_test, y_test = prep(test_df)
    print(f"[split] train {len(y_train):,} | val {len(y_val):,} | test {len(y_test):,} "
          f"| churn rate {y_train.mean():.1%}")

    model, model_name = build_model(y_train, args.seed)
    print(f"[train] {model_name}")

    if model_name == "xgboost":
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        rounds = int(model.best_iteration) + 1
        print(f"[train] early stopping chose {rounds} boosting rounds")
    else:
        model.fit(np.vstack([X_train, X_val]), np.concatenate([y_train, y_val]))
        rounds = int(model.n_iter_)
        print(f"[train] early stopping chose {rounds} boosting rounds")

    # Threshold picked on validation data, never on test
    threshold = best_f1_threshold(y_val, model.predict_proba(X_val)[:, 1])

    test_proba = model.predict_proba(X_test)[:, 1]
    metrics = {
        "model": model_name,
        "boosting_rounds": rounds,
        "roc_auc": round(roc_auc_score(y_test, test_proba), 4),
        "pr_auc": round(average_precision_score(y_test, test_proba), 4),
        "at_threshold_0.5": evaluate(y_test, test_proba, 0.5),
        "at_tuned_threshold": evaluate(y_test, test_proba, threshold),
    }

    print(f"\n[test] ROC-AUC {metrics['roc_auc']} | PR-AUC {metrics['pr_auc']}")
    for key in ("at_threshold_0.5", "at_tuned_threshold"):
        m = metrics[key]
        print(f"[test] {key:<20} thr={m['threshold']:<5} precision={m['precision']} "
              f"recall={m['recall']} f1={m['f1']}")

    # Top features, if the model exposes importances
    if hasattr(model, "feature_importances_"):
        imp = pd.Series(model.feature_importances_, index=bundle["feature_names"])
        print("\n[importance] top 10 features:")
        print(imp.sort_values(ascending=False).head(10).round(4).to_string())

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "model_name": model_name,
            "threshold": threshold,
            "feature_names": bundle["feature_names"],
            "metrics": metrics,
        },
        MODEL_PATH,
    )
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    print(f"\nSaved {MODEL_PATH} and {METRICS_PATH}")


if __name__ == "__main__":
    main()
