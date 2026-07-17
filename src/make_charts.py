"""
Renders static charts (matplotlib, PNG) for the repo README and results/
directory. Uses the same validated palette as the published web page for
visual consistency between the two surfaces.
"""
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from src.agents.validator_agent import ValidatorAgent
from src.agents.analyst_agent import AnalystAgent
from src.integrate import build_analytic_master

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

INK = "#0b0b0b"
SECONDARY_INK = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
SURFACE = "#fcfcfb"
BLUE = "#2a78d6"
GREEN = "#008300"
RED = "#e34948"
AQUA = "#1baf7a"
VIOLET = "#4a3aa7"

plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "axes.edgecolor": GRID,
        "axes.labelcolor": SECONDARY_INK,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "font.family": "sans-serif",
        "font.size": 11,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": True,
    }
)


def chart_retention_by_segment(master: pd.DataFrame):
    segments = [
        ("First-Generation", master["first_gen_flag"] == 1, master["first_gen_flag"] == 0),
        ("Pell-Eligible", master["pell_eligible"] == 1, master["pell_eligible"] == 0),
        ("On-Campus Housing", master["housing_on_campus"] == 1, master["housing_on_campus"] == 0),
    ]
    labels, yes_rates, no_rates = [], [], []
    for name, yes_mask, no_mask in segments:
        labels.append(name)
        yes_rates.append(master.loc[yes_mask, "retained_year2"].mean())
        no_rates.append(master.loc[no_mask, "retained_year2"].mean())

    x = np.arange(len(labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    b1 = ax.bar(x - width / 2, yes_rates, width, label="Yes", color=BLUE, zorder=3)
    b2 = ax.bar(x + width / 2, no_rates, width, label="No", color=MUTED, zorder=3)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.0%}", (bar.get_x() + bar.get_width() / 2, h), ha="center",
                        va="bottom", fontsize=9.5, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("First-year retention rate")
    ax.set_title("Retention rate by student segment", loc="left", fontsize=13, fontweight="bold", color=INK)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "chart_retention_by_segment.png", dpi=160)
    plt.close(fig)


def chart_roc_curve(model, master):
    from sklearn.model_selection import train_test_split
    from src.agents.analyst_agent import FEATURES, TARGET

    data = master.dropna(subset=[f for f in FEATURES if f != "unmet_need_amount_k"] + ["unmet_need_amount", TARGET]).copy()
    data["unmet_need_amount_k"] = data["unmet_need_amount"] / 1000.0
    X, y = data[FEATURES], data[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression

    scaler = StandardScaler().fit(X_train)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        clf = LogisticRegression(max_iter=2000).fit(scaler.transform(X_train), y_train)
        proba = clf.predict_proba(scaler.transform(X_test))[:, 1]
    fpr, tpr, _ = roc_curve(y_test, proba)

    fig, ax = plt.subplots(figsize=(5.5, 5.2))
    ax.plot(fpr, tpr, color=BLUE, linewidth=2.4, label=f"Model (AUC = {model.auc_test:.3f})", zorder=3)
    ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1.4, linestyle="--", label="Chance (AUC = 0.500)")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("Retention model: ROC curve (held-out test set)", loc="left", fontsize=12.5,
                 fontweight="bold", color=INK)
    ax.legend(frameon=False, loc="lower right")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "chart_roc_curve.png", dpi=160)
    plt.close(fig)


def chart_odds_ratios(model):
    ors = model.odds_ratios.sort_values("odds_ratio")
    labels = ors.index.tolist()
    vals = ors["odds_ratio"].values
    lo = ors["ci_low"].values
    hi = ors["ci_high"].values

    fig, ax = plt.subplots(figsize=(7.5, 5))
    y = np.arange(len(labels))
    colors = [RED if v < 1 else GREEN for v in vals]
    ax.hlines(y, lo, hi, color=MUTED, linewidth=1.6, zorder=2)
    ax.scatter(vals, y, color=colors, s=70, zorder=3)
    ax.axvline(1.0, color=INK, linewidth=1, linestyle="--", zorder=1)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Odds ratio (95% CI) — values > 1 favor retention, < 1 hurt it")
    ax.set_title("What predicts first-year retention", loc="left", fontsize=13, fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "chart_odds_ratios.png", dpi=160)
    plt.close(fig)


def chart_calibration(model):
    mean_pred, frac_pos = model.calibration
    fig, ax = plt.subplots(figsize=(5.5, 5.2))
    ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1.4, linestyle="--", label="Perfect calibration")
    ax.plot(mean_pred, frac_pos, color=VIOLET, linewidth=2.2, marker="o", markersize=6,
            label=f"Model (Brier = {model.brier_score:.3f})")
    ax.set_xlabel("Mean predicted retention probability")
    ax.set_ylabel("Observed retention rate")
    ax.set_title("Model calibration (held-out test set)", loc="left", fontsize=12.5,
                 fontweight="bold", color=INK)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "chart_calibration.png", dpi=160)
    plt.close(fig)


def chart_finance_trend():
    finance = pd.read_csv(DATA_DIR / "finance_budget.csv")
    trend = finance.groupby("fiscal_year")[["revenue_usd", "expenditure_usd"]].sum() / 1_000_000
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(trend.index, trend["revenue_usd"], color=BLUE, linewidth=2.4, marker="o", label="Revenue")
    ax.plot(trend.index, trend["expenditure_usd"], color=GREEN, linewidth=2.4, marker="o", label="Expenditure")
    ax.set_ylabel("$ millions (illustrative, university-level)")
    ax.set_xlabel("Fiscal year")
    ax.set_title("Simulated finance trend across divisions", loc="left", fontsize=13,
                 fontweight="bold", color=INK)
    ax.legend(frameon=False, loc="upper left")
    ax.set_xticks(trend.index)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "chart_finance_trend.png", dpi=160)
    plt.close(fig)


def chart_hr_headcount():
    hr = pd.read_csv(DATA_DIR / "hr_employees.csv")
    active = hr[hr["separation_year"].isna()]
    counts = active.groupby("division").size().sort_values()
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.barh(counts.index, counts.values, color=BLUE, zorder=3)
    for i, v in enumerate(counts.values):
        ax.annotate(str(v), (v, i), va="center", ha="left", fontsize=9.5, color=INK,
                    xytext=(4, 0), textcoords="offset points")
    ax.set_xlabel("Active headcount (simulated)")
    ax.set_title("Illustrative staffing by division", loc="left", fontsize=13, fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "chart_hr_headcount.png", dpi=160)
    plt.close(fig)


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    validator = ValidatorAgent()
    cleaned, _ = validator.run()
    master = build_analytic_master(cleaned)

    analyst = AnalystAgent()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        model = analyst.run(master)

    chart_retention_by_segment(master)
    chart_roc_curve(model, master)
    chart_odds_ratios(model)
    chart_calibration(model)
    chart_finance_trend()
    chart_hr_headcount()
    print(f"Wrote 6 charts to {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
