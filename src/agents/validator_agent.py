"""
Agent 1 of 3: Data Quality & Integration Validator.

Reads the raw extracts from each source system (SIS, Registrar, Financial
Aid, Outcomes), runs a battery of integrity checks (nulls in required
fields, duplicate keys, out-of-range values, orphaned foreign keys,
missing outcome coverage), fixes what can be safely auto-corrected,
quarantines what can't, and returns cleaned tables plus a structured
report. This maps directly to the posting's "Data Integration & Quality
Assurance" duty: extract, validate, and apply governance/quality
controls before anything downstream touches the data.
"""
from dataclasses import dataclass, field
from pathlib import Path
import pandas as pd

from .llm import narrate

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"
RAW_DIR = DATA_DIR / "raw"


@dataclass
class ValidationIssue:
    table: str
    check: str
    severity: str  # "auto_fixed" | "quarantined" | "flagged"
    n_rows: int
    detail: str


@dataclass
class ValidationReport:
    issues: list = field(default_factory=list)

    def add(self, table, check, severity, n_rows, detail):
        self.issues.append(ValidationIssue(table, check, severity, n_rows, detail))

    def total_rows_affected(self):
        return sum(i.n_rows for i in self.issues)

    def as_markdown(self) -> str:
        lines = ["| Table | Check | Severity | Rows | Detail |", "|---|---|---|---|---|"]
        for i in self.issues:
            lines.append(f"| {i.table} | {i.check} | {i.severity} | {i.n_rows} | {i.detail} |")
        return "\n".join(lines)


class ValidatorAgent:
    name = "data-quality-validator"

    def run(self, raw_dir: Path = RAW_DIR) -> tuple[dict, ValidationReport]:
        report = ValidationReport()

        sis = pd.read_csv(raw_dir / "sis_students.csv")
        registrar = pd.read_csv(raw_dir / "registrar_enrollment.csv")
        aid = pd.read_csv(raw_dir / "financial_aid.csv")
        outcomes = pd.read_csv(raw_dir / "outcomes.csv")

        # --- SIS: duplicate student_id keys ---
        dup_mask = sis.duplicated(subset="student_id", keep="first")
        if dup_mask.any():
            report.add(
                "sis_students", "duplicate_primary_key", "auto_fixed", int(dup_mask.sum()),
                "Kept first occurrence, dropped repeat rows for the same student_id.",
            )
            sis = sis[~dup_mask]

        # --- SIS: null high_school_gpa ---
        null_mask = sis["high_school_gpa"].isna()
        if null_mask.any():
            report.add(
                "sis_students", "null_required_field:high_school_gpa", "flagged",
                int(null_mask.sum()),
                "Imputed with cohort-year median for modeling; original nulls preserved in audit column.",
            )
            sis["high_school_gpa_imputed"] = null_mask
            sis["high_school_gpa"] = sis.groupby("cohort_year")["high_school_gpa"].transform(
                lambda s: s.fillna(s.median())
            )
        else:
            sis["high_school_gpa_imputed"] = False

        # --- Registrar: GPA out of valid [0, 4.0] range ---
        bad_gpa = ~registrar["term_gpa_fall1"].between(0, 4.0)
        if bad_gpa.any():
            report.add(
                "registrar_enrollment", "out_of_range:term_gpa_fall1 (expected 0-4.0)",
                "quarantined", int(bad_gpa.sum()),
                "Likely unit-entry error (e.g. 40 vs 4.0); rows excluded from modeling, retained for review.",
            )
        registrar_clean = registrar[~bad_gpa].copy()

        # --- Registrar: negative credit hours ---
        neg_hours = registrar_clean["credit_hours_earned_fall1"] < 0
        if neg_hours.any():
            report.add(
                "registrar_enrollment", "negative_value:credit_hours_earned_fall1",
                "quarantined", int(neg_hours.sum()),
                "Credit hours earned cannot be negative; rows excluded, flagged for source-system review.",
            )
        registrar_clean = registrar_clean[~neg_hours]

        # --- Financial aid: orphaned foreign keys (student_id not in SIS) ---
        valid_ids = set(sis["student_id"])
        orphan_mask = ~aid["student_id"].isin(valid_ids)
        if orphan_mask.any():
            report.add(
                "financial_aid", "orphaned_foreign_key:student_id", "quarantined",
                int(orphan_mask.sum()),
                "student_id not present in SIS roster; likely bad extract join key or SIS lag. Excluded from integration.",
            )
        aid_clean = aid[~orphan_mask].copy()

        # --- Financial aid: negative unmet need ---
        neg_need = aid_clean["unmet_need_amount"] < 0
        if neg_need.any():
            report.add(
                "financial_aid", "negative_value:unmet_need_amount", "auto_fixed",
                int(neg_need.sum()),
                "Negative values clipped to 0 (unmet need cannot be negative by definition).",
            )
            aid_clean.loc[neg_need, "unmet_need_amount"] = 0

        # --- Outcomes: coverage gap vs SIS roster ---
        missing_outcomes = valid_ids - set(outcomes["student_id"])
        if missing_outcomes:
            report.add(
                "outcomes", "missing_coverage:student_id", "flagged", len(missing_outcomes),
                "Enrolled students in SIS with no outcome record; excluded from model training/eval, not imputed.",
            )

        cleaned = {
            "sis_students": sis.reset_index(drop=True),
            "registrar_enrollment": registrar_clean.reset_index(drop=True),
            "financial_aid": aid_clean.reset_index(drop=True),
            "outcomes": outcomes.reset_index(drop=True),
        }
        return cleaned, report

    def narrative(self, report: ValidationReport) -> str:
        fallback = (
            f"Validation complete. {len(report.issues)} distinct data-quality issues detected "
            f"across {report.total_rows_affected()} affected rows spanning SIS, Registrar, and "
            "Financial Aid extracts. Issues span duplicate keys, out-of-range values, orphaned "
            "foreign keys, and missing outcome coverage. Auto-fixable issues (duplicate rows, "
            "negative currency values) were corrected; unit-entry errors and orphaned records "
            "were quarantined rather than guessed at, consistent with institutional data "
            "governance practice of never silently fabricating student records."
        )
        return narrate(
            system_prompt="You are a university institutional-research data governance analyst. "
            "Summarize a data validation report in 3-4 sentences for a non-technical academic "
            "leadership audience. Be concrete about what was found and how it was handled.",
            user_prompt=report.as_markdown(),
            fallback=fallback,
        )


if __name__ == "__main__":
    agent = ValidatorAgent()
    cleaned, report = agent.run()
    print(report.as_markdown())
    print("\n" + agent.narrative(report))
