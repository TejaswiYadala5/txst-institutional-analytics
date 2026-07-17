"""
Eval harness for the three-agent pipeline.

This is the project's answer to "model validation" and "evals" as a
first-class deliverable, not an afterthought: each agent has a concrete,
automatically-scored pass/fail suite, run every time the pipeline runs.

- ValidatorAgent evals: were the 7 deliberately injected data-quality
  issues (src/inject_issues.py) actually detected, with roughly the right
  row counts? This scores detection recall against a known ground truth,
  the same way you'd eval any classifier.
- AnalystAgent evals: does the retention model beat a naive baseline
  (Brier score), generalize (train/test AUC gap), and recover the correct
  *direction* of effect for every engineered predictor at p<0.05? The
  true signs are known because we wrote the data-generating process.
- ReportingAgent evals: structural/content checks that the executive
  briefing has every required section, states compliance language, cites
  a concrete performance number, and stays within an executive-readable
  length -- not a rubric of "sounds nice," but a rubric of "would this
  actually be usable in a real leadership meeting."
"""
import json
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path

from src.agents.validator_agent import ValidatorAgent
from src.agents.analyst_agent import AnalystAgent, FEATURES
from src.agents.reporting_agent import ReportingAgent, REQUIRED_SECTIONS
from src.integrate import build_analytic_master

RESULTS_DIR = Path(__file__).resolve().parent.parent.parent / "results"

# Ground truth from src/inject_issues.py -- (table, check_prefix, expected_row_range)
EXPECTED_VALIDATOR_ISSUES = [
    ("sis_students", "duplicate_primary_key", (25, 35)),
    ("sis_students", "null_required_field:high_school_gpa", (80, 100)),
    ("registrar_enrollment", "out_of_range:term_gpa_fall1", (10, 20)),
    ("registrar_enrollment", "negative_value:credit_hours_earned_fall1", (3, 10)),
    ("financial_aid", "orphaned_foreign_key:student_id", (8, 16)),
    ("financial_aid", "negative_value:unmet_need_amount", (3, 9)),
    ("outcomes", "missing_coverage:student_id", (15, 25)),
]

# Ground truth sign of each predictor's effect on retention, from the
# data-generating logistic model in src/generate_data.py.
EXPECTED_SIGNS = {
    "high_school_gpa": 1,
    "credit_hours_attempted_fall1": 1,
    "term_gpa_fall1": 1,
    "first_gen_flag": -1,
    "housing_on_campus": 1,
    "pell_eligible": -1,
    "unmet_need_amount_k": -1,
    "advising_contacts_year1": 1,
    "employed_hours_per_week": -1,
}


@dataclass
class EvalCheck:
    suite: str
    name: str
    passed: bool
    detail: str


@dataclass
class EvalSuiteResult:
    checks: list = field(default_factory=list)

    def add(self, suite, name, passed, detail):
        self.checks.append(EvalCheck(suite, name, passed, detail))

    def pass_rate(self, suite=None):
        checks = [c for c in self.checks if suite is None or c.suite == suite]
        if not checks:
            return None
        return sum(c.passed for c in checks) / len(checks)

    def as_markdown(self) -> str:
        lines = ["| Suite | Check | Result | Detail |", "|---|---|---|---|"]
        for c in self.checks:
            mark = "PASS" if c.passed else "FAIL"
            lines.append(f"| {c.suite} | {c.name} | {mark} | {c.detail} |")
        overall = self.pass_rate()
        lines.append("")
        lines.append(f"**Overall: {sum(c.passed for c in self.checks)}/{len(self.checks)} checks passed "
                      f"({overall:.0%})**")
        for suite in sorted(set(c.suite for c in self.checks)):
            rate = self.pass_rate(suite)
            lines.append(f"- {suite}: {rate:.0%}")
        return "\n".join(lines)


def eval_validator(report_issues) -> list:
    results = EvalSuiteResult()
    for table, check_prefix, (lo, hi) in EXPECTED_VALIDATOR_ISSUES:
        match = next(
            (i for i in report_issues if i.table == table and i.check.startswith(check_prefix)),
            None,
        )
        if match is None:
            results.add("validator", f"{table}:{check_prefix}", False, "Not detected at all")
        else:
            ok = lo <= match.n_rows <= hi
            results.add(
                "validator", f"{table}:{check_prefix}", ok,
                f"detected {match.n_rows} rows (expected {lo}-{hi})",
            )
    return results.checks


def eval_analyst(model_result) -> list:
    results = EvalSuiteResult()

    naive_brier = model_result.base_rate * (1 - model_result.base_rate)
    beats_naive = model_result.brier_score < naive_brier
    results.add(
        "analyst", "beats_naive_baseline_brier", beats_naive,
        f"model={model_result.brier_score:.4f} vs naive={naive_brier:.4f}",
    )

    gap = model_result.auc_train - model_result.auc_test
    not_overfit = -0.03 <= gap <= 0.08
    results.add(
        "analyst", "train_test_auc_gap_reasonable", not_overfit,
        f"train={model_result.auc_train:.3f} test={model_result.auc_test:.3f} gap={gap:.3f}",
    )

    results.add(
        "analyst", "auc_above_random", model_result.auc_test > 0.65,
        f"test AUC={model_result.auc_test:.3f} (threshold 0.65)",
    )

    ors = model_result.odds_ratios
    for feat, expected_sign in EXPECTED_SIGNS.items():
        row = ors.loc[feat]
        actual_sign = 1 if row.coef > 0 else -1
        significant = row.p_value < 0.05
        ok = (actual_sign == expected_sign) and significant
        results.add(
            "analyst", f"correct_effect_direction:{feat}", ok,
            f"coef={row.coef:.3f} (expected sign {'+' if expected_sign > 0 else '-'}), p={row.p_value:.3f}",
        )
    return results.checks


def eval_reporting(briefing_text: str, model_result) -> list:
    results = EvalSuiteResult()

    for section in REQUIRED_SECTIONS:
        present = section in briefing_text
        results.add("reporting", f"has_section:{section.strip('# ')}", present, "present" if present else "MISSING")

    ferpa_mentioned = "FERPA" in briefing_text
    results.add("reporting", "mentions_ferpa_compliance", ferpa_mentioned, "FERPA cited" if ferpa_mentioned else "not found")

    auc_str = f"{model_result.auc_test:.3f}"
    cites_metric = auc_str in briefing_text
    results.add("reporting", "cites_concrete_auc_metric", cites_metric, f"looked for '{auc_str}'")

    word_count = len(re.findall(r"\S+", briefing_text))
    length_ok = 250 <= word_count <= 1200
    results.add("reporting", "executive_readable_length", length_ok, f"{word_count} words (target 250-1200)")

    no_errors = "[LLM narration unavailable" not in briefing_text and "Traceback" not in briefing_text
    results.add("reporting", "no_generation_errors", no_errors, "clean" if no_errors else "error text leaked into report")

    return results.checks


def run_all_evals():
    validator = ValidatorAgent()
    cleaned, validation_report = validator.run()
    master = build_analytic_master(cleaned)

    analyst = AnalystAgent()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        model_result = analyst.run(master)

    reporter = ReportingAgent()
    briefing = reporter.run(
        validation_report, model_result, analyst.narrative(model_result), validator.narrative(validation_report)
    )

    results = EvalSuiteResult()
    results.checks.extend(eval_validator(validation_report.issues))
    results.checks.extend(eval_analyst(model_result))
    results.checks.extend(eval_reporting(briefing, model_result))
    return results


def main():
    results = run_all_evals()
    md = results.as_markdown()
    print(md)

    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "eval_report.md").write_text(md)
    (RESULTS_DIR / "eval_report.json").write_text(
        json.dumps(
            {
                "overall_pass_rate": results.pass_rate(),
                "suite_pass_rates": {
                    s: results.pass_rate(s) for s in sorted(set(c.suite for c in results.checks))
                },
                "checks": [
                    {"suite": c.suite, "name": c.name, "passed": bool(c.passed), "detail": c.detail}
                    for c in results.checks
                ],
            },
            indent=2,
        )
    )
    print(f"\nWrote eval_report.md / eval_report.json to {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
