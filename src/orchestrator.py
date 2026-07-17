"""
Runs the full validate -> integrate -> analyze -> report pipeline and
writes every artifact to results/. This is the single entry point a
recruiter or reviewer would run to reproduce everything end to end.
"""
import json
import warnings
from pathlib import Path

import pandas as pd

from src.agents.validator_agent import ValidatorAgent
from src.agents.analyst_agent import AnalystAgent
from src.agents.reporting_agent import ReportingAgent
from src.integrate import build_analytic_master
from src.evals.eval_harness import run_all_evals

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def main():
    RESULTS_DIR.mkdir(exist_ok=True)

    print("[1/3] Validator agent: checking data quality across source systems...")
    validator = ValidatorAgent()
    cleaned, validation_report = validator.run()
    (RESULTS_DIR / "validation_report.md").write_text(validation_report.as_markdown())
    validation_narrative = validator.narrative(validation_report)
    print(f"      {len(validation_report.issues)} issue types found, "
          f"{validation_report.total_rows_affected()} rows affected.")

    master = build_analytic_master(cleaned)
    master.to_csv(RESULTS_DIR / "analytic_student_master.csv", index=False)
    print(f"      Integrated analytic file: {len(master):,} students, {master.shape[1]} columns.")

    print("[2/3] Analyst agent: fitting and validating retention model...")
    analyst = AnalystAgent()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        model_result = analyst.run(master)
    model_narrative = analyst.narrative(model_result)
    print(f"      Test AUC = {model_result.auc_test:.3f} (train AUC = {model_result.auc_train:.3f})")

    metrics = {
        "auc_test": model_result.auc_test,
        "auc_train": model_result.auc_train,
        "accuracy_test": model_result.accuracy_test,
        "brier_score": model_result.brier_score,
        "n_train": model_result.n_train,
        "n_test": model_result.n_test,
        "base_rate": model_result.base_rate,
        "confusion_matrix": model_result.confusion.tolist(),
        "top_predictors": model_result.top_predictors,
    }
    (RESULTS_DIR / "model_metrics.json").write_text(json.dumps(metrics, indent=2))
    model_result.odds_ratios.to_csv(RESULTS_DIR / "odds_ratios.csv")

    print("[3/3] Reporting agent: drafting executive briefing...")
    reporter = ReportingAgent()
    briefing = reporter.run(validation_report, model_result, model_narrative, validation_narrative)
    (RESULTS_DIR / "executive_briefing.md").write_text(briefing)

    print("[evals] Scoring pipeline against ground truth...")
    eval_results = run_all_evals()
    (RESULTS_DIR / "eval_report.md").write_text(eval_results.as_markdown())
    (RESULTS_DIR / "eval_report.json").write_text(
        json.dumps(
            {
                "overall_pass_rate": eval_results.pass_rate(),
                "suite_pass_rates": {
                    s: eval_results.pass_rate(s) for s in sorted(set(c.suite for c in eval_results.checks))
                },
                "checks": [
                    {"suite": c.suite, "name": c.name, "passed": bool(c.passed), "detail": c.detail}
                    for c in eval_results.checks
                ],
            },
            indent=2,
        )
    )
    print(f"      {sum(c.passed for c in eval_results.checks)}/{len(eval_results.checks)} eval checks passed.")

    print(f"\nDone. Artifacts written to {RESULTS_DIR}/")
    return cleaned, master, model_result, validation_report, eval_results


if __name__ == "__main__":
    main()
