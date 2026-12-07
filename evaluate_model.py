"""
Customer Churn Model Evaluation
-------------------------------
Evaluates models/churn_model.pkl on the held-out test split and writes
everything to the reports/ folder:

    reports/evaluation_metrics.json    all headline metrics
    reports/confusion_matrix.png
    reports/roc_curve.png
    reports/precision_recall_curve.png
    reports/threshold_analysis.png     precision / recall / F1 across thresholds
    reports/calibration_curve.png      are predicted probabilities trustworthy?
    reports/feature_importance.png     permutation importance on the test set
    reports/lift_by_decile.csv         how well the top-scored customers capture churners
    reports/test_predictions.csv       probability and flag for every test row

Usage:
    python evaluate_model.py
    python evaluate_model.py --seed 42 --test-size 0.2   # keep same as training

Requires: numpy, pandas, scikit-learn, joblib, matplotlib
"""

import argparse
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    matthews_corrcoef,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split

DATA_PATH = Path("data/churn_features.csv")
PIPELINE_PATH = Path("models/feature_pipeline.pkl")
MODEL_PATH = Path("models/churn_model.pkl")
REPORT_DIR = Path("reports")


def save_fig(name):
    plt.tight_layout()
    plt.savefig(REPORT_DIR / name, dpi=130)
    plt.close()


def plot_confusion(y, pred):
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay(confusion_matrix(y, pred), display_labels=["Stayed", "Churned"]).plot(
        ax=ax, cmap="Blues", colorbar=False
    )
    ax.set_title("Confusion matrix (test set)")
    save_fig("confusion_matrix.png")


def plot_roc(y, proba, auc):
    fpr, tpr, _ = roc_curve(y, proba)
    plt.figure(figsize=(5.5, 4.5))
    plt.plot(fpr, tpr, lw=2, label=f"Model (AUC = {auc:.3f})")
    plt.plot([0, 1], [0, 1], "--", color="gray", label="Random guess")
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate (recall)")
    plt.title("ROC curve")
    plt.legend(loc="lower right")
    save_fig("roc_curve.png")


def plot_pr(y, proba, ap):
    prec, rec, _ = precision_recall_curve(y, proba)
    plt.figure(figsize=(5.5, 4.5))
    plt.plot(rec, prec, lw=2, label=f"Model (AP = {ap:.3f})")
    plt.axhline(y.mean(), ls="--", color="gray", label=f"Baseline ({y.mean():.2f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-recall curve")
    plt.legend(loc="upper right")
    save_fig("precision_recall_curve.png")


def plot_thresholds(y, proba, chosen):
    prec, rec, thr = precision_recall_curve(y, proba)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-9, None)
    plt.figure(figsize=(6.5, 4.5))
    plt.plot(thr, prec[:-1], label="Precision")
    plt.plot(thr, rec[:-1], label="Recall")
    plt.plot(thr, f1, label="F1")
    plt.axvline(chosen, ls="--", color="gray", label=f"Saved threshold ({chosen:.2f})")
    plt.xlabel("Decision threshold")
    plt.title("Threshold analysis")
    plt.legend()
    save_fig("threshold_analysis.png")


def plot_calibration(y, proba):
    frac_pos, mean_pred = calibration_curve(y, proba, n_bins=10, strategy="quantile")
    plt.figure(figsize=(5.5, 4.5))
    plt.plot(mean_pred, frac_pos, "o-", label="Model")
    plt.plot([0, 1], [0, 1], "--", color="gray", label="Perfectly calibrated")
    plt.xlabel("Mean predicted probability")
    plt.ylabel("Actual churn rate")
    plt.title("Calibration curve")
    plt.legend()
    save_fig("calibration_curve.png")


def lift_table(y, proba):
    d = pd.DataFrame({"y": y, "p": proba}).sort_values("p", ascending=False).reset_index(drop=True)
    d["decile"] = pd.qcut(d.index, 10, labels=range(1, 11))
    t = d.groupby("decile", observed=True).agg(customers=("y", "size"), churners=("y", "sum"))
    t["churn_rate"] = (t["churners"] / t["customers"]).round(4)
    t["lift"] = (t["churn_rate"] / y.mean()).round(2)
    t["cum_capture_pct"] = (t["churners"].cumsum() / y.sum() * 100).round(1)
    return t.reset_index()


def plot_importance(model, X, y, names):
    result = permutation_importance(
        model, X, y, scoring="roc_auc", n_repeats=5, random_state=0, n_jobs=-1
    )
    imp = pd.Series(result.importances_mean, index=names).sort_values(ascending=False).head(15)
    plt.figure(figsize=(7, 5.5))
    imp[::-1].plot.barh(color="steelblue")
    plt.xlabel("Drop in ROC-AUC when feature is shuffled")
    plt.title("Top 15 features (permutation importance)")
    save_fig("feature_importance.png")
    return imp


def main():
    p = argparse.ArgumentParser(description="Evaluate churn model.")
    p.add_argument("--test-size", type=float, default=0.2, help="must match training")
    p.add_argument("--seed", type=int, default=42, help="must match training")
    args = p.parse_args()

    REPORT_DIR.mkdir(exist_ok=True)

    df = pd.read_csv(DATA_PATH)
    fp = joblib.load(PIPELINE_PATH)
    mb = joblib.load(MODEL_PATH)
    model, threshold, target = mb["model"], mb["threshold"], fp["target"]

    # Same split call as feature_engineering.py and train_model.py
    _, test_df = train_test_split(
        df, test_size=args.test_size, stratify=df[target], random_state=args.seed
    )
    X = fp["pipeline"].transform(test_df.drop(columns=[target]))
    y = test_df[target].to_numpy()

    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= threshold).astype(int)

    auc = roc_auc_score(y, proba)
    ap = average_precision_score(y, proba)
    tn, fp_, fn, tp = confusion_matrix(y, pred).ravel()
    report = classification_report(y, pred, target_names=["Stayed", "Churned"], output_dict=True)

    lift = lift_table(y, proba)
    top_decile_lift = float(lift.loc[0, "lift"])
    top_30_capture = float(lift.loc[2, "cum_capture_pct"])

    metrics = {
        "model": mb["model_name"],
        "test_rows": int(len(y)),
        "churn_rate": round(float(y.mean()), 4),
        "threshold": round(float(threshold), 3),
        "roc_auc": round(auc, 4),
        "pr_auc": round(ap, 4),
        "brier_score": round(brier_score_loss(y, proba), 4),
        "mcc": round(matthews_corrcoef(y, pred), 4),
        "accuracy": round(report["accuracy"], 4),
        "precision_churn": round(report["Churned"]["precision"], 4),
        "recall_churn": round(report["Churned"]["recall"], 4),
        "f1_churn": round(report["Churned"]["f1-score"], 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp_), "fn": int(fn), "tp": int(tp)},
        "top_decile_lift": top_decile_lift,
        "top_30pct_customers_capture_pct_of_churners": top_30_capture,
    }

    plot_confusion(y, pred)
    plot_roc(y, proba, auc)
    plot_pr(y, proba, ap)
    plot_thresholds(y, proba, threshold)
    plot_calibration(y, proba)
    imp = plot_importance(model, X, y, fp["feature_names"])

    lift.to_csv(REPORT_DIR / "lift_by_decile.csv", index=False)
    out = test_df.copy()
    out["churn_probability"] = proba.round(4)
    out["predicted_churn"] = pred
    out.to_csv(REPORT_DIR / "test_predictions.csv", index=False)
    (REPORT_DIR / "evaluation_metrics.json").write_text(json.dumps(metrics, indent=2))

    print(f"Test set: {len(y):,} rows, churn rate {y.mean():.1%}, threshold {threshold:.2f}\n")
    print(classification_report(y, pred, target_names=["Stayed", "Churned"], digits=3))
    print(f"ROC-AUC {auc:.4f} | PR-AUC {ap:.4f} | Brier {metrics['brier_score']} | MCC {metrics['mcc']}")
    print(f"Confusion matrix: TN={tn} FP={fp_} FN={fn} TP={tp}")
    print(f"Top-decile lift {top_decile_lift}x | top 30% of customers capture "
          f"{top_30_capture}% of churners")
    print("\nTop 5 features by permutation importance:")
    print(imp.head(5).round(4).to_string())
    print(f"\nSaved report files to {REPORT_DIR}/")


if __name__ == "__main__":
    main()
