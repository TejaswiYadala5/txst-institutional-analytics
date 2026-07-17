"""
Joins the validator agent's cleaned source tables into a single analytic
file, one row per student, ready for modeling. This is the "integrate"
half of the posting's "Extracts, transforms, validates, and integrates
data from multiple university systems" duty (validation lives in
validator_agent.py; this module owns the transform/join).
"""
import pandas as pd


def build_analytic_master(cleaned: dict) -> pd.DataFrame:
    sis = cleaned["sis_students"]
    registrar = cleaned["registrar_enrollment"]
    aid = cleaned["financial_aid"]
    outcomes = cleaned["outcomes"]

    df = sis.merge(registrar, on=["student_id", "cohort_year"], how="inner")
    df = df.merge(aid, on="student_id", how="inner")
    df = df.merge(outcomes[["student_id", "retained_year2", "graduated_6yr"]], on="student_id", how="inner")

    df = df.drop_duplicates(subset="student_id")
    return df.reset_index(drop=True)
