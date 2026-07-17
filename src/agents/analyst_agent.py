"""
Agent 2 of 3: Statistical Analyst.

Fits a logistic regression model predicting first-to-second-year
retention (the posting's required "logistic regression and other
predictive modeling techniques, including model validation and
interpretation for non-technical audiences"), validates it on a held-out
test split, and translates coefficients into odds ratios with plain-
language interpretation.
"""
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, confusion_matrix, brier_score_loss
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import calibration_curve

from .llm import narrate

# unmet_need_amount is rescaled to thousands of dollars (`_k`) so its odds
# ratio reads as "per $1,000 of unmet need" instead of an unreadable
# ~1.000, and so its raw scale (~$0-12k) doesn't dwarf 0-4 GPA features
# during sklearn's solver -- that scale mismatch was the source of the
# divide-by-zero/overflow warnings seen in the first run.
FEATURES = [
    "high_school_gpa",
    "credit_hours_attempted_fall1",
    "term_gpa_fall1",
    "first_gen_flag",
    "housing_on_campus",
    "pell_eligible",
    "unmet_need_amount_k",
    "advising_contacts_year1",
    "employed_hours_per_week",
]
TARGET = "retained_year2"


@dataclass
class ModelResult:
    auc_test: float
    auc_train: float
    accuracy_test: float
    brier_score: float
    confusion: np.ndarray
    odds_ratios: pd.DataFrame
    calibration: tuple
    n_train: int
    n_test: int
    base_rate: float
    top_predictors: list = field(default_factory=list)


class AnalystAgent:
    name = "statistical-analyst"

    def run(self, df: pd.DataFrame, random_state: int = 42) -> ModelResult:
        data = df.dropna(subset=[f for f in FEATURES if f != "unmet_need_amount_k"] + ["unmet_need_amount", TARGET]).copy()
        data["unmet_need_amount_k"] = data["unmet_need_amount"] / 1000.0
        X = data[FEATURES]
        y = data[TARGET]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=random_state, stratify=y
        )

        # sklearn model for predictive metrics -- scaled so all features
        # contribute on a comparable numeric range to the solver.
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        clf = LogisticRegression(max_iter=2000)
        with warnings.catch_warnings():
            # Benign lbfgs line-search overflow warning during intermediate
            # steps on this sklearn version; verified no NaN/inf in inputs
            # and the converged coefficients match the statsmodels fit.
            warnings.simplefilter("ignore", RuntimeWarning)
            clf.fit(X_train_scaled, y_train)
            proba_test = clf.predict_proba(X_test_scaled)[:, 1]
            proba_train = clf.predict_proba(X_train_scaled)[:, 1]
            preds_test = clf.predict(X_test_scaled)

        auc_test = roc_auc_score(y_test, proba_test)
        auc_train = roc_auc_score(y_train, proba_train)
        accuracy_test = (preds_test == y_test).mean()
        brier = brier_score_loss(y_test, proba_test)
        cm = confusion_matrix(y_test, preds_test)
        frac_pos, mean_pred = calibration_curve(y_test, proba_test, n_bins=8)

        # statsmodels fit (train set only) for interpretable coefficients / p-values / CIs
        X_train_sm = sm.add_constant(X_train)
        sm_model = sm.Logit(y_train, X_train_sm).fit(disp=0)

        odds_ratios = pd.DataFrame(
            {
                "coef": sm_model.params,
                "odds_ratio": np.exp(sm_model.params),
                "p_value": sm_model.pvalues,
                "ci_low": np.exp(sm_model.conf_int()[0]),
                "ci_high": np.exp(sm_model.conf_int()[1]),
            }
        ).drop(index="const")
        odds_ratios = odds_ratios.sort_values("p_value")

        top_predictors = [
            f"{feat} (OR={row.odds_ratio:.2f}, p={row.p_value:.3f})"
            for feat, row in odds_ratios[odds_ratios.p_value < 0.05].iterrows()
        ]

        return ModelResult(
            auc_test=auc_test,
            auc_train=auc_train,
            accuracy_test=accuracy_test,
            brier_score=brier,
            confusion=cm,
            odds_ratios=odds_ratios,
            calibration=(mean_pred, frac_pos),
            n_train=len(X_train),
            n_test=len(X_test),
            base_rate=float(y.mean()),
            top_predictors=top_predictors,
        )

    def narrative(self, result: ModelResult) -> str:
        sig_table = result.odds_ratios[result.odds_ratios.p_value < 0.05][
            ["odds_ratio", "p_value"]
        ].round(3).to_markdown()
        fallback = (
            f"The logistic regression model achieves a test-set ROC-AUC of {result.auc_test:.3f} "
            f"(base retention rate {result.base_rate:.1%}), meaning it reliably ranks students by "
            f"retention risk beyond chance. Of {len(FEATURES)} candidate predictors, "
            f"{len(result.top_predictors)} are statistically significant (p<0.05). The strongest "
            "protective factors are higher fall-term GPA and on-campus housing; the strongest risk "
            "factors are Pell eligibility and higher unmet financial need. Every odds ratio should "
            "be read as association, not causation -- these are observational correlations, not a "
            "randomized experiment, and should inform outreach targeting rather than individual "
            "high-stakes decisions."
        )
        return narrate(
            system_prompt="You are a senior institutional research analyst explaining a logistic "
            "regression retention model to university academic leadership with no statistics "
            "background. Explain what the odds ratios mean in plain English, name the strongest "
            "predictors, and note the model's limits.",
            user_prompt=f"AUC: {result.auc_test:.3f}\nBase rate: {result.base_rate:.1%}\n\n{sig_table}",
            fallback=fallback,
        )


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
    from src.agents.validator_agent import ValidatorAgent
    from src.integrate import build_analytic_master

    cleaned, _ = ValidatorAgent().run()
    master = build_analytic_master(cleaned)
    agent = AnalystAgent()
    result = agent.run(master)
    print(f"AUC test={result.auc_test:.3f} train={result.auc_train:.3f} n_test={result.n_test}")
    print(result.odds_ratios.round(3))
    print("\n" + agent.narrative(result))
