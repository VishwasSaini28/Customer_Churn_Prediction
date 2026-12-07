"""
Customer Churn Predictor - Streamlit app (light pastel red theme)
-----------------------------------------------------------------
Pages (sidebar):
    Single Customer    enter one customer's details, see risk gauge + contract what-if
    Batch Scoring      upload a CSV, rank customers, charts, filters, downloads
    Segment Analysis   risk by contract / internet / payment / tenure group, heatmap
    Model Performance  ROC, precision-recall, threshold explorer, lift and gains

Run (from the project folder):
    pip install streamlit
    streamlit run app.py

Needs, in the same folder:
    predict.py, clean_churn_data.py, feature_engineering.py
    models/feature_pipeline.pkl, models/churn_model.pkl
    reports/test_predictions.csv, reports/evaluation_metrics.json   (from evaluation.py)
    generate_churn_data.py                                          (optional, for sample data)
    .streamlit/config.toml                                          (pastel red theme)
"""

import io
import json
import os
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
os.chdir(BASE)  # model/report paths are relative to the project folder
sys.path.insert(0, str(BASE))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import precision_recall_curve, roc_auc_score, roc_curve

from predict import MODEL_PATH, PIPELINE_PATH, load_artifacts, required_columns, risk_tier, score

try:
    from generate_churn_data import generate_churn_data

    SAMPLE_OK = True
except ImportError:
    SAMPLE_OK = False

st.set_page_config(page_title="Churn Predictor", page_icon="📉", layout="wide")

# ------------------------------------------------------------------ theme
INK, BG, PANEL = "#4A2C2C", "#FFF5F5", "#FFFBFB"
GRID, EDGE = "#F5DADA", "#E8BFBF"
LOW, MID, HIGH, ACCENT = "#F7CFCF", "#EE9B9B", "#D65A5A", "#E88A8A"
TIERS = ["Low", "Medium", "High"]
TIER_COLORS = {"Low": LOW, "Medium": MID, "High": HIGH}
HEAT = LinearSegmentedColormap.from_list("pastel_red", ["#FFF3F3", "#F7C4C4", "#E88A8A", "#C94F4F"])
TENURE_ORDER = ["0-12", "13-24", "25-48", "49+"]

plt.rcParams.update(
    {"text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "font.size": 10}
)

st.markdown(
    """
    <style>
    .card { background: #FFFFFF; border: 1px solid #F5CACA; border-radius: 14px;
            padding: 14px 16px; box-shadow: 0 1px 4px rgba(224,122,122,.18); margin-bottom: 8px; }
    .card .label { font-size: .75rem; color: #9A5F5F; text-transform: uppercase; letter-spacing: .05em; }
    .card .value { font-size: 1.7rem; font-weight: 700; color: #C24E4E; line-height: 1.3; }
    .card .sub { font-size: .8rem; color: #9A5F5F; }
    .stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] > button {
        background: #F7C4C4; color: #7A2E2E; border: 1px solid #EE9B9B; border-radius: 10px; }
    .stButton > button:hover, .stDownloadButton > button:hover,
    [data-testid="stFormSubmitButton"] > button:hover { background: #EE9B9B; color: #FFFFFF; border-color: #D65A5A; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------ model
if not (MODEL_PATH.exists() and PIPELINE_PATH.exists()):
    st.error("Model files not found. Run feature_engineering.py and train_model.py first.")
    st.stop()


@st.cache_resource(show_spinner=False)
def get_artifacts():
    return load_artifacts()


FP, MB = get_artifacts()
THRESHOLD = float(MB["threshold"])

# ------------------------------------------------------------------ sidebar
st.sidebar.markdown("## 📉 Churn Predictor")
PAGES = ["Single Customer", "Batch Scoring", "Segment Analysis", "Model Performance"]
page = st.sidebar.radio("Navigate", PAGES, label_visibility="collapsed")
st.sidebar.divider()
_min_high = round(min(THRESHOLD + 0.01, 0.98), 2)
HIGH_CUT = st.sidebar.slider(
    "High-risk cutoff", _min_high, 0.99, max(0.75, _min_high), 0.01,
    help="Risk scores at or above this value are labelled High.",
)
st.sidebar.caption(f"Flag threshold (from training): {THRESHOLD:.2f}")
st.sidebar.caption("Scores rank customers. They are not literal churn percentages.")
if st.get_option("theme.base") != "light":
    st.sidebar.warning("Pastel theme not loaded. Put .streamlit/config.toml next to app.py and restart the app.")


# ------------------------------------------------------------------ helpers
def card(label, value, sub=""):
    return (f'<div class="card"><div class="label">{label}</div>'
            f'<div class="value">{value}</div><div class="sub">{sub}</div></div>')


def cards(items):
    for col, (label, value, sub) in zip(st.columns(len(items)), items):
        col.markdown(card(label, value, sub), unsafe_allow_html=True)


def csv_button(label, df, name, key):
    st.download_button(label, df.to_csv(index=False).encode("utf-8"),
                       file_name=name, mime="text/csv", key=key)


def with_tiers(df):
    df = df.copy()
    df["predicted_churn"] = np.where(df["churn_probability"] >= THRESHOLD, "Yes", "No")
    df["risk_tier"] = [risk_tier(p, THRESHOLD, HIGH_CUT) for p in df["churn_probability"]]
    return df


def make_fig(w=6.0, h=3.6):
    fig, ax = plt.subplots(figsize=(w, h))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(PANEL)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(EDGE)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    return fig, ax


def set_title(ax, text):
    ax.set_title(text, loc="left", fontsize=12, fontweight="bold", color=INK, pad=10)


def show_chart(fig, filename, key):
    """Draw a chart and add a PNG download button under it."""
    st.pyplot(fig)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    st.download_button("Download chart (PNG)", buf.getvalue(), file_name=filename,
                       mime="image/png", key=key)


# ------------------------------------------------------------------ charts: scoring
def chart_gauge(p):
    fig, ax = plt.subplots(figsize=(7, 1.8))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    for a, b, color, name in [(0, THRESHOLD, LOW, "Low"), (THRESHOLD, HIGH_CUT, MID, "Medium"),
                              (HIGH_CUT, 1.0, HIGH, "High")]:
        ax.barh(0, b - a, left=a, color=color, edgecolor="white", height=0.6)
        ax.text((a + b) / 2, 0, name, ha="center", va="center", fontsize=9, color=INK)
    ax.plot([p, p], [-0.38, 0.38], color=INK, lw=3)
    ax.text(p, 0.42, f"{p:.2f}", ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.5, 0.95)
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel("Risk score")
    return fig


def chart_whatif(d):
    names, vals = list(d.keys()), list(d.values())
    fig, ax = make_fig(5.6, 3.2)
    colors = [HIGH if v >= HIGH_CUT else MID if v >= THRESHOLD else LOW for v in vals]
    bars = ax.bar(names, vals, color=colors, edgecolor=EDGE)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", fontsize=9)
    ax.axhline(THRESHOLD, ls="--", color=INK, lw=1)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Risk score")
    set_title(ax, "Same customer, different contract")
    return fig


def chart_tier_counts(df):
    counts = df["risk_tier"].value_counts().reindex(TIERS, fill_value=0)
    total = max(int(counts.sum()), 1)
    fig, ax = make_fig(5.4, 3.6)
    bars = ax.bar(TIERS, counts.values, color=[TIER_COLORS[t] for t in TIERS], edgecolor=EDGE)
    for b, v in zip(bars, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:,}\n({v / total:.0%})",
                ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, counts.max() * 1.3 + 1)
    ax.set_ylabel("Customers")
    set_title(ax, "Customers by risk tier")
    return fig


def chart_score_hist(df):
    fig, ax = make_fig(6.4, 3.6)
    ax.hist(df["churn_probability"], bins=25, range=(0, 1), color=ACCENT, edgecolor="white")
    ax.axvline(THRESHOLD, ls="--", color=INK, lw=1.2, label=f"Flag threshold {THRESHOLD:.2f}")
    ax.axvline(HIGH_CUT, ls=":", color=HIGH, lw=1.8, label=f"High cutoff {HIGH_CUT:.2f}")
    ax.set_xlabel("Risk score")
    ax.set_ylabel("Customers")
    ax.legend(frameon=False)
    set_title(ax, "Distribution of risk scores")
    return fig


# ------------------------------------------------------------------ segment helpers + charts
def add_tenure_group(df):
    df = df.copy()
    if "tenure" in df.columns:
        df["TenureGroup"] = pd.cut(df["tenure"], [-1, 12, 24, 48, np.inf], labels=TENURE_ORDER).astype(str)
    if "SeniorCitizen" in df.columns:
        df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"}).fillna(df["SeniorCitizen"].astype(str))
    return df


def segment_table(df, col):
    g = df.groupby(col).agg(
        customers=("churn_probability", "size"),
        avg_risk_score=("churn_probability", "mean"),
        flagged_pct=("predicted_churn", lambda s: (s == "Yes").mean() * 100),
        high_risk=("risk_tier", lambda s: int((s == "High").sum())),
    ).reset_index()
    g["avg_risk_score"] = g["avg_risk_score"].round(3)
    g["flagged_pct"] = g["flagged_pct"].round(1)
    if col == "TenureGroup":
        g["_o"] = g[col].map({v: i for i, v in enumerate(TENURE_ORDER)})
        return g.sort_values("_o").drop(columns="_o").reset_index(drop=True)
    return g.sort_values("avg_risk_score", ascending=False).reset_index(drop=True)


def chart_segment_risk(seg, col, overall):
    labels = [f"{v}  (n={n:,})" for v, n in zip(seg[col], seg["customers"])]
    fig, ax = make_fig(6.2, 0.9 + 0.55 * len(seg))
    ax.grid(axis="y", visible=False)
    bars = ax.barh(labels[::-1], seg["avg_risk_score"][::-1], color=ACCENT, edgecolor=EDGE)
    for b, v in zip(bars, seg["avg_risk_score"][::-1]):
        ax.text(v + 0.01, b.get_y() + b.get_height() / 2, f"{v:.2f}", va="center", fontsize=9)
    ax.axvline(overall, ls="--", color=INK, lw=1, label=f"Overall average {overall:.2f}")
    ax.set_xlim(0, max(seg["avg_risk_score"].max() * 1.2, overall * 1.2, 0.1))
    ax.set_xlabel("Average risk score")
    ax.legend(frameon=False, loc="lower right")
    set_title(ax, f"Average risk by {col}")
    return fig


def chart_segment_mix(df, seg, col):
    mix = pd.crosstab(df[col], df["risk_tier"], normalize="index").reindex(columns=TIERS, fill_value=0)
    mix = mix.reindex(seg[col])
    fig, ax = make_fig(6.2, 0.9 + 0.55 * len(seg))
    ax.grid(axis="y", visible=False)
    left = np.zeros(len(mix))
    names = list(mix.index)[::-1]
    for tier in TIERS:
        vals = mix[tier].to_numpy()[::-1]
        ax.barh(names, vals, left=left, color=TIER_COLORS[tier], edgecolor="white", label=tier)
        left += vals
    ax.set_xlim(0, 1)
    ax.set_xlabel("Share of customers")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    set_title(ax, f"Risk tier mix by {col}")
    return fig


def chart_heatmap(df, a, b):
    pv = df.pivot_table(index=a, columns=b, values="churn_probability", aggfunc="mean")
    cnt = df.pivot_table(index=a, columns=b, values="churn_probability", aggfunc="size")
    lo, hi = float(np.nanmin(pv.values)), float(np.nanmax(pv.values))
    fig, ax = make_fig(6.4, 1.6 + 0.6 * len(pv))
    ax.grid(False)
    im = ax.imshow(pv.values, cmap=HEAT, vmin=lo, vmax=max(hi, lo + 1e-6), aspect="auto")
    ax.set_xticks(range(len(pv.columns)))
    ax.set_xticklabels(pv.columns, rotation=20, ha="right")
    ax.set_yticks(range(len(pv.index)))
    ax.set_yticklabels(pv.index)
    for i in range(pv.shape[0]):
        for j in range(pv.shape[1]):
            v = pv.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.2f}\nn={int(cnt.values[i, j])}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax).set_label("Average risk score")
    set_title(ax, f"Average risk: {a} x {b}")
    return fig


# ------------------------------------------------------------------ performance helpers + charts
def metrics_at(y, p, t):
    pred = p >= t
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    tn = int((~pred & (y == 0)).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    return {
        "threshold": round(float(t), 3), "precision": precision, "recall": recall,
        "f1": 2 * precision * recall / max(precision + recall, 1e-9),
        "fpr": fp / max(fp + tn, 1), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "flagged": tp + fp, "flagged_share": (tp + fp) / max(len(y), 1),
    }


def lift_table(y, p):
    d = pd.DataFrame({"y": y, "p": p}).sort_values("p", ascending=False).reset_index(drop=True)
    d["decile"] = pd.qcut(d.index, 10, labels=range(1, 11))
    t = d.groupby("decile", observed=True).agg(customers=("y", "size"), churners=("y", "sum")).reset_index()
    t["churn_rate"] = (t["churners"] / t["customers"]).round(4)
    t["lift"] = (t["churn_rate"] / y.mean()).round(2)
    t["cum_capture_pct"] = (t["churners"].cumsum() / y.sum() * 100).round(1)
    return t


def chart_roc(y, p, m):
    fpr, tpr, _ = roc_curve(y, p)
    fig, ax = make_fig(5.2, 4.3)
    ax.fill_between(fpr, tpr, color=LOW, alpha=0.6)
    ax.plot(fpr, tpr, color=HIGH, lw=2.2, label=f"Model (AUC {roc_auc_score(y, p):.3f})")
    ax.plot([0, 1], [0, 1], "--", color=EDGE, label="Random guess")
    ax.scatter([m["fpr"]], [m["recall"]], color=INK, zorder=5, label=f"Threshold {m['threshold']:.2f}")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate (recall)")
    ax.legend(frameon=False, loc="lower right")
    set_title(ax, "ROC curve")
    return fig


def chart_pr(y, p, m):
    prec, rec, _ = precision_recall_curve(y, p)
    fig, ax = make_fig(5.2, 4.3)
    ax.fill_between(rec, prec, color=LOW, alpha=0.6)
    ax.plot(rec, prec, color=HIGH, lw=2.2, label="Model")
    ax.axhline(y.mean(), ls="--", color=EDGE, label=f"Baseline {y.mean():.2f}")
    ax.scatter([m["recall"]], [m["precision"]], color=INK, zorder=5, label=f"Threshold {m['threshold']:.2f}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, loc="upper right")
    set_title(ax, "Precision-recall curve")
    return fig


def chart_confusion(m):
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    fig, ax = make_fig(4.6, 4.0)
    ax.grid(False)
    ax.imshow(cm, cmap=HEAT)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Predicted stay", "Predicted churn"])
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Stayed", "Churned"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=14, fontweight="bold")
    set_title(ax, f"Confusion matrix at {m['threshold']:.2f}")
    return fig


def chart_thresholds(y, p, t):
    grid = np.linspace(0.05, 0.95, 91)
    rows = [metrics_at(y, p, g) for g in grid]
    fig, ax = make_fig(6.4, 4.0)
    ax.plot(grid, [r["precision"] for r in rows], color=MID, lw=2.2, label="Precision")
    ax.plot(grid, [r["recall"] for r in rows], color=HIGH, lw=2.2, label="Recall")
    ax.plot(grid, [r["f1"] for r in rows], color=INK, lw=1.6, ls="--", label="F1")
    ax.axvline(t, color=ACCENT, lw=2, alpha=0.8)
    ax.set_xlabel("Decision threshold")
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False)
    set_title(ax, "Precision, recall and F1 by threshold")
    return fig


def chart_lift(lt, base):
    fig, ax = make_fig(6.0, 3.8)
    ax.bar(lt["decile"].astype(int), lt["churn_rate"] * 100, color=ACCENT, edgecolor=EDGE)
    ax.axhline(base * 100, ls="--", color=INK, lw=1, label=f"Average churn rate {base:.0%}")
    ax.set_xticks(range(1, 11))
    ax.set_xlabel("Risk decile (1 = highest-risk 10% of customers)")
    ax.set_ylabel("Actual churn rate (%)")
    ax.legend(frameon=False)
    set_title(ax, "Churn rate by risk decile")
    return fig


def chart_gains(lt):
    x = [0] + list(lt["decile"].astype(int) * 10)
    y = [0] + list(lt["cum_capture_pct"])
    fig, ax = make_fig(6.0, 3.8)
    ax.fill_between(x, y, color=LOW, alpha=0.6)
    ax.plot(x, y, color=HIGH, lw=2.2, marker="o", label="Model")
    ax.plot([0, 100], [0, 100], "--", color=EDGE, label="Random targeting")
    ax.set_xlabel("% of customers contacted (highest risk first)")
    ax.set_ylabel("% of churners reached")
    ax.legend(frameon=False, loc="lower right")
    set_title(ax, "Cumulative gains")
    return fig


# ================================================================== pages
def page_single():
    st.title("Single Customer")
    st.caption("Enter a customer's details to see their churn risk.")

    req = set(required_columns(FP))
    cats = dict(zip(FP["categorical_cols"], FP["pipeline"].named_transformers_["cat"].categories_))

    def pick(box, col, label, default=None):
        if col not in cats:
            return None
        opts = [str(o) for o in cats[col]]
        return box.selectbox(label, opts, index=opts.index(default) if default in opts else 0)

    with st.form("single_form"):
        c1, c2, c3 = st.columns(3)
        row = {}
        c1.markdown("**Customer**")
        row["gender"] = pick(c1, "gender", "Gender")
        if "SeniorCitizen" in req:
            row["SeniorCitizen"] = 1 if c1.selectbox("Senior citizen", ["No", "Yes"]) == "Yes" else 0
        row["Partner"] = pick(c1, "Partner", "Has partner")
        row["Dependents"] = pick(c1, "Dependents", "Has dependents")
        c1.markdown("**Activity**")
        if "SupportTickets" in req:
            row["SupportTickets"] = c1.number_input("Support tickets", 0, 50, 1)
        if "LatePayments" in req:
            row["LatePayments"] = c1.number_input("Late payments", 0, 50, 0)
        if "AvgMonthlyUsageGB" in req:
            row["AvgMonthlyUsageGB"] = c1.number_input("Avg monthly usage (GB)", 0.0, 500.0, 30.0, 1.0)

        c2.markdown("**Account**")
        row["Contract"] = pick(c2, "Contract", "Contract", "Month-to-month")
        row["PaymentMethod"] = pick(c2, "PaymentMethod", "Payment method", "Electronic check")
        row["PaperlessBilling"] = pick(c2, "PaperlessBilling", "Paperless billing", "Yes")
        row["tenure"] = c2.slider("Tenure (months)", 1, 72, 12)
        row["MonthlyCharges"] = c2.number_input("Monthly charges", 10.0, 200.0, 70.0, 1.0)
        c2.markdown("**Phone**")
        row["PhoneService"] = pick(c2, "PhoneService", "Phone service", "Yes")
        row["MultipleLines"] = pick(c2, "MultipleLines", "Multiple lines", "No")

        c3.markdown("**Internet services**")
        row["InternetService"] = pick(c3, "InternetService", "Internet service", "Fiber optic")
        addons = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
        labels = ["Online security", "Online backup", "Device protection", "Tech support", "Streaming TV", "Streaming movies"]
        for col, label in zip(addons, labels):
            row[col] = pick(c3, col, label, "No")
        c3.caption("Total charges are estimated as monthly charges x tenure.")
        submitted = st.form_submit_button("Predict churn risk")

    if submitted:
        row = {k: v for k, v in row.items() if v is not None}
        if row.get("InternetService") == "No":
            for col in addons:
                if col in row:
                    row[col] = "No"
        if row.get("PhoneService") == "No" and "MultipleLines" in row:
            row["MultipleLines"] = "No"
        row["TotalCharges"] = round(row["MonthlyCharges"] * row["tenure"], 2)

        res, _ = score(pd.DataFrame([row]), FP, MB, HIGH_CUT)
        whatif = {}
        if "Contract" in cats:
            alts = pd.DataFrame([dict(row, Contract=str(o)) for o in cats["Contract"]])
            alt_res, _ = score(alts, FP, MB, HIGH_CUT)
            whatif = dict(zip(alt_res["Contract"], alt_res["churn_probability"]))
        st.session_state["single"] = {"row": row, "p": float(res["churn_probability"].iloc[0]), "whatif": whatif}

    s = st.session_state.get("single")
    if not s:
        st.info("Fill in the form and click Predict.")
        return

    p = s["p"]
    tier = risk_tier(p, THRESHOLD, HIGH_CUT)
    st.divider()
    cards([
        ("Risk score", f"{p:.2f}", "0 = very unlikely, 1 = very likely"),
        ("Decision", "Likely to churn" if p >= THRESHOLD else "Likely to stay", f"threshold {THRESHOLD:.2f}"),
        ("Risk tier", tier, f"High starts at {HIGH_CUT:.2f}"),
    ])
    show_chart(chart_gauge(p), "risk_gauge.png", "dl_gauge")

    if s["whatif"]:
        st.subheader("What if the contract were different?")
        st.caption("Model estimate for the same customer with only the contract changed. "
                   "It shows how the model reads the contract, not a guaranteed result.")
        show_chart(chart_whatif(s["whatif"]), "contract_whatif.png", "dl_whatif")

    report = pd.DataFrame([dict(s["row"], churn_probability=round(p, 4),
                                predicted_churn="Yes" if p >= THRESHOLD else "No", risk_tier=tier)])
    csv_button("Download customer report (CSV)", report, "customer_report.csv", "dl_single")


def run_scoring(raw, label, sig):
    scored, skipped = score(raw, FP, MB, HIGH_CUT)
    if scored.empty:
        st.error("No rows could be scored: every row has missing values in required columns.")
        return
    st.session_state["batch"] = {"label": label, "scored": scored, "skipped": skipped, "n_input": len(raw)}
    st.session_state["batch_sig"] = sig


def page_batch():
    st.title("Batch Scoring")
    st.caption("Upload a CSV of customers to rank them by churn risk.")

    needed = required_columns(FP)
    with st.expander("Required columns and CSV template"):
        st.write(", ".join(needed))
        st.caption("A customerID column is optional and is kept in the results. A Churn column is ignored.")
        csv_button("Download CSV template", pd.DataFrame(columns=["customerID"] + needed),
                   "customer_template.csv", "dl_template")

    up = st.file_uploader("Upload customer CSV", type=["csv"])
    if up is not None:
        sig = f"{up.name}-{up.size}"
        if st.session_state.get("batch_sig") != sig:
            try:
                run_scoring(pd.read_csv(up), up.name, sig)
            except SystemExit as e:
                st.error(str(e))
            except Exception as e:
                st.error(f"Could not read that file: {e}")
    if SAMPLE_OK and st.button("Or try with sample data (300 customers)"):
        run_scoring(generate_churn_data(300, 0.26, 7, 0.02).drop(columns=["Churn"]), "Sample data", "sample")

    b = st.session_state.get("batch")
    if not b:
        st.info("Upload a file or try the sample data to see results.")
        return

    df = with_tiers(b["scored"])
    st.markdown(f"**Source:** {b['label']}")
    if len(b["skipped"]):
        st.warning(f"{len(b['skipped']):,} row(s) were skipped because required columns had missing values.")
        csv_button("Download skipped rows (CSV)", b["skipped"], "skipped_rows.csv", "dl_skipped")

    flagged = int((df["predicted_churn"] == "Yes").sum())
    cards([
        ("Customers scored", f"{len(df):,}", f"of {b['n_input']:,} uploaded"),
        ("Flagged to churn", f"{flagged:,}", f"{flagged / len(df):.0%} of customers"),
        ("High risk", f"{int((df['risk_tier'] == 'High').sum()):,}", f"score at or above {HIGH_CUT:.2f}"),
        ("Average risk score", f"{df['churn_probability'].mean():.2f}", "across all customers"),
    ])

    left, right = st.columns(2)
    with left:
        show_chart(chart_tier_counts(df), "risk_tiers.png", "dl_tiers")
    with right:
        show_chart(chart_score_hist(df), "risk_distribution.png", "dl_hist")

    st.subheader("Scored customers")
    chosen = st.multiselect("Show risk tiers", TIERS, default=TIERS)
    view = df[df["risk_tier"].isin(chosen)]
    st.dataframe(view, hide_index=True)
    csv_button("Download scored customers (CSV)", view, "churn_predictions.csv", "dl_scored")

    st.subheader("Top customers to contact")
    n = st.slider("How many?", 5, min(100, len(df)) if len(df) > 5 else 5, min(20, len(df)))
    top = df.head(n)
    st.dataframe(top, hide_index=True)
    csv_button("Download contact list (CSV)", top, "top_risk_customers.csv", "dl_top")


def page_segments():
    st.title("Segment Analysis")
    st.caption("Which groups of customers carry the most churn risk?")
    b = st.session_state.get("batch")
    if not b:
        st.info("Score a batch of customers on the Batch Scoring page first.")
        return

    df = add_tenure_group(with_tiers(b["scored"]))
    options = [c for c in ["Contract", "InternetService", "PaymentMethod", "TenureGroup", "PaperlessBilling",
                           "SeniorCitizen", "Partner", "Dependents", "gender"] if c in df.columns]
    col = st.selectbox("Segment by", options)
    seg = segment_table(df, col)
    overall = float(df["churn_probability"].mean())

    left, right = st.columns(2)
    with left:
        show_chart(chart_segment_risk(seg, col, overall), f"risk_by_{col}.png", "dl_seg_risk")
    with right:
        show_chart(chart_segment_mix(df, seg, col), f"tier_mix_by_{col}.png", "dl_seg_mix")

    st.dataframe(seg, hide_index=True)
    csv_button("Download segment table (CSV)", seg, f"segments_{col}.csv", "dl_seg_table")
    st.caption("Small groups give noisy averages, so check the customer count (n) before drawing conclusions.")

    st.subheader("Two-way heatmap")
    h1, h2 = st.columns(2)
    a = h1.selectbox("Rows", options, index=0, key="heat_a")
    c = h2.selectbox("Columns", options, index=min(1, len(options) - 1), key="heat_b")
    if a == c:
        st.warning("Pick two different columns for the heatmap.")
    else:
        show_chart(chart_heatmap(df, a, c), f"heatmap_{a}_{c}.png", "dl_heat")


def page_performance():
    st.title("Model Performance")
    st.caption("How well the model works on customers it has never seen.")

    pred_path, met_path = Path("reports/test_predictions.csv"), Path("reports/evaluation_metrics.json")
    if not (pred_path.exists() and met_path.exists()):
        st.info("Run evaluation.py first to create the files in the reports folder.")
        return
    preds = pd.read_csv(pred_path, usecols=["Churn", "churn_probability"])
    saved = json.loads(met_path.read_text())
    y, p = preds["Churn"].to_numpy(), preds["churn_probability"].to_numpy()

    tab1, tab2, tab3 = st.tabs(["Overview", "Threshold explorer", "Lift and gains"])

    with tab1:
        m = metrics_at(y, p, saved["threshold"])
        cards([
            ("ROC-AUC", f"{saved['roc_auc']:.3f}", "1.0 is perfect, 0.5 is random"),
            ("PR-AUC", f"{saved['pr_auc']:.3f}", f"baseline {y.mean():.2f}"),
            ("Recall", f"{m['recall']:.2f}", "share of churners caught"),
            ("Precision", f"{m['precision']:.2f}", "flagged customers who churn"),
            ("F1", f"{m['f1']:.2f}", "balance of the two"),
        ])
        l, r = st.columns(2)
        with l:
            show_chart(chart_roc(y, p, m), "roc_curve.png", "dl_roc")
        with r:
            show_chart(chart_pr(y, p, m), "precision_recall_curve.png", "dl_pr")
        csv_button("Download test predictions (CSV)", preds.assign(churn_probability=preds["churn_probability"].round(4)),
                   "test_predictions.csv", "dl_preds")

    with tab2:
        st.write("Move the slider to see the trade-off: a lower threshold catches more churners "
                 "but flags more customers who would have stayed.")
        t = st.slider("Decision threshold", 0.05, 0.95, float(round(saved["threshold"], 2)), 0.01)
        m = metrics_at(y, p, t)
        cards([
            ("Recall", f"{m['recall']:.2f}", f"{m['tp']:,} of {m['tp'] + m['fn']:,} churners caught"),
            ("Precision", f"{m['precision']:.2f}", f"{m['tp']:,} of {m['flagged']:,} flagged"),
            ("F1", f"{m['f1']:.2f}", ""),
            ("Customers flagged", f"{m['flagged']:,}", f"{m['flagged_share']:.0%} of test customers"),
        ])
        l, r = st.columns(2)
        with l:
            show_chart(chart_confusion(m), "confusion_matrix.png", "dl_cm")
        with r:
            show_chart(chart_thresholds(y, p, t), "threshold_analysis.png", "dl_thr")
        report = pd.DataFrame([m]).drop(columns=["fpr"])
        csv_button("Download metrics at this threshold (CSV)", report, "metrics_at_threshold.csv", "dl_metrics")

    with tab3:
        st.write("Customers are sorted from highest to lowest risk and split into 10 equal groups.")
        lt = lift_table(y, p)
        top3 = float(lt.loc[2, "cum_capture_pct"])
        cards([
            ("Top-decile lift", f"{lt.loc[0, 'lift']:.2f}x", "churn rate vs average"),
            ("Top 30% capture", f"{top3:.0f}%", "of all churners"),
        ])
        l, r = st.columns(2)
        with l:
            show_chart(chart_lift(lt, y.mean()), "lift_by_decile.png", "dl_lift")
        with r:
            show_chart(chart_gains(lt), "cumulative_gains.png", "dl_gains")
        st.dataframe(lt, hide_index=True)
        csv_button("Download lift table (CSV)", lt, "lift_by_decile.csv", "dl_lift_table")


# ------------------------------------------------------------------ router
{
    "Single Customer": page_single,
    "Batch Scoring": page_batch,
    "Segment Analysis": page_segments,
    "Model Performance": page_performance,
}[page]()
