"""
Generates a synthetic, student-level institutional dataset for Texas State
University, calibrated to real published aggregate benchmarks (IPEDS, via
Data USA / NCES, retrieved July 2026):

    - Total enrollment (2024):      40,674  (34,604 FT / 6,070 PT)
    - First-year retention rate:    80%
    - Six-year graduation rate:     55.3%
    - Enrollment ethnicity share:   Hispanic/Latino 39.8%, White 36.5%,
                                     Black/African American 9.25%

No real student records are used or accessed anywhere in this project --
every row below is randomly generated. Values not directly published
(e.g. overall gender split, financial aid amounts, advising contact
counts) are modeled as reasonable assumptions and are flagged as such in
README.md. This mirrors a common real-world IR task: building a
representative analytic file from multiple source systems.

Five source-system tables are produced, mimicking the kind of siloed data
a university's SIS, Registrar, Financial Aid, HR, and Finance/Budget
systems would hold. A separate integration step (see src/integrate.py)
joins them into a single analytic file.
"""
import numpy as np
import pandas as pd
from pathlib import Path

RNG_SEED = 42
N_STUDENTS = 6000
COHORT_YEARS = [2019, 2020, 2021, 2022, 2023]
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

TARGET_RETENTION_RATE = 0.80
TARGET_GRAD_RATE = 0.553

ETHNICITY_SHARES = {
    "Hispanic/Latino": 0.398,
    "White": 0.365,
    "Black/African American": 0.0925,
    "Asian": 0.05,
    "Two or More Races": 0.05,
    "International": 0.02,
    "Other/Unknown": 0.0245,
}

COLLEGES = [
    "College of Science and Engineering",
    "McCoy College of Business",
    "College of Education",
    "College of Fine Arts and Communication",
    "College of Health Professions",
    "College of Liberal Arts",
    "University College (Undeclared)",
]
COLLEGE_WEIGHTS = [0.22, 0.16, 0.13, 0.10, 0.15, 0.16, 0.08]


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def calibrate_intercept(logit_no_intercept, target_rate, rng, tol=0.0015, max_iter=60):
    """Bisection search for the intercept that makes the simulated population
    mean hit the target rate, given fixed per-row logit contributions."""
    lo, hi = -6.0, 6.0
    for _ in range(max_iter):
        mid = (lo + hi) / 2
        p = sigmoid(logit_no_intercept + mid)
        draws = rng.random(len(p)) < p
        rate = draws.mean()
        if abs(rate - target_rate) < tol:
            return mid, draws
        if rate < target_rate:
            lo = mid
        else:
            hi = mid
    return mid, draws


def generate():
    rng = np.random.default_rng(RNG_SEED)
    n = N_STUDENTS

    student_id = np.array([f"S{100000 + i}" for i in range(n)])
    cohort_year = rng.choice(COHORT_YEARS, size=n, p=[0.18, 0.19, 0.20, 0.21, 0.22])
    gender = rng.choice(["Female", "Male"], size=n, p=[0.57, 0.43])
    ethnicity = rng.choice(
        list(ETHNICITY_SHARES.keys()), size=n, p=list(ETHNICITY_SHARES.values())
    )
    first_gen = rng.choice([1, 0], size=n, p=[0.34, 0.66])
    residency = rng.choice(["In-State", "Out-of-State"], size=n, p=[0.92, 0.08])
    intended_college = rng.choice(COLLEGES, size=n, p=COLLEGE_WEIGHTS)

    hs_gpa = np.clip(rng.normal(3.35, 0.42, size=n), 2.0, 4.0).round(2)
    admit_test_score = np.clip(rng.normal(1090, 120, size=n), 750, 1500).round(0)

    housing_on_campus = rng.choice([1, 0], size=n, p=[0.46, 0.54])
    credit_hours_attempted = np.clip(rng.normal(14.2, 2.3, size=n), 6, 21).round(0)
    credit_hours_earned = np.clip(
        credit_hours_attempted - np.abs(rng.normal(0.8, 1.6, size=n)), 0, None
    ).round(0)
    term_gpa = np.clip(
        rng.normal(0.55 * hs_gpa + 1.1, 0.55, size=n), 0.0, 4.0
    ).round(2)

    pell_eligible = rng.choice([1, 0], size=n, p=[0.42, 0.58])
    need_based_aid = np.where(
        pell_eligible == 1, np.clip(rng.normal(7200, 2200, size=n), 0, None), 0
    ).round(0)
    merit_aid = np.clip(rng.normal(1800, 1500, size=n) * (hs_gpa - 2.5).clip(0), 0, None).round(0)
    unmet_need = np.where(
        pell_eligible == 1,
        np.clip(rng.normal(4200, 2100, size=n), 0, None),
        np.clip(rng.normal(900, 800, size=n), 0, None),
    ).round(0)

    advising_contacts_year1 = rng.poisson(2.1, size=n).clip(0, 8)
    employed_hours_per_week = np.clip(rng.normal(9, 9, size=n), 0, 40).round(0)

    # ---- Outcome 1: first-to-second-year retention ----
    logit_no_int = (
        1.05 * (hs_gpa - 3.35)
        + 0.045 * (credit_hours_attempted - 14.2)
        - 0.30 * first_gen
        + 0.28 * housing_on_campus
        - 0.28 * pell_eligible
        - 0.00006 * unmet_need
        + 0.11 * advising_contacts_year1
        - 0.028 * np.clip(employed_hours_per_week - 15, 0, None)
        + 1.15 * (term_gpa - 2.8)
    )
    intercept, retained_year2 = calibrate_intercept(logit_no_int, TARGET_RETENTION_RATE, rng)
    retained_year2 = retained_year2.astype(int)

    # ---- Outcome 2: six-year graduation (conditioned loosely on retention) ----
    logit_grad_no_int = (
        1.6 * retained_year2
        + 0.55 * (hs_gpa - 3.35)
        - 0.20 * first_gen
        + 0.15 * housing_on_campus
        - 0.10 * pell_eligible
        + 0.35 * (term_gpa - 2.8)
    )
    grad_intercept, graduated_6yr = calibrate_intercept(
        logit_grad_no_int, TARGET_GRAD_RATE, rng
    )
    graduated_6yr = graduated_6yr.astype(int)

    sis_students = pd.DataFrame(
        {
            "student_id": student_id,
            "cohort_year": cohort_year,
            "gender": gender,
            "ethnicity": ethnicity,
            "first_gen_flag": first_gen,
            "residency": residency,
            "intended_college": intended_college,
            "high_school_gpa": hs_gpa,
            "admit_test_score": admit_test_score.astype(int),
        }
    )

    registrar_enrollment = pd.DataFrame(
        {
            "student_id": student_id,
            "cohort_year": cohort_year,
            "housing_on_campus": housing_on_campus,
            "credit_hours_attempted_fall1": credit_hours_attempted.astype(int),
            "credit_hours_earned_fall1": credit_hours_earned.astype(int),
            "term_gpa_fall1": term_gpa,
            "advising_contacts_year1": advising_contacts_year1,
            "employed_hours_per_week": employed_hours_per_week.astype(int),
        }
    )

    financial_aid = pd.DataFrame(
        {
            "student_id": student_id,
            "pell_eligible": pell_eligible,
            "need_based_aid_amount": need_based_aid,
            "merit_aid_amount": merit_aid,
            "unmet_need_amount": unmet_need,
        }
    )

    outcomes = pd.DataFrame(
        {
            "student_id": student_id,
            "cohort_year": cohort_year,
            "retained_year2": retained_year2,
            "graduated_6yr": graduated_6yr,
        }
    )

    # ---- Secondary systems: HR + Finance (illustrative, university-level) ----
    divisions = [
        "Academic Affairs",
        "Student Success",
        "Enrollment Management",
        "Finance & Support Services",
        "Information Technology",
        "University Advancement",
    ]
    n_emp = 1400
    emp_rng = np.random.default_rng(RNG_SEED + 1)
    hire_year = emp_rng.integers(2005, 2025, size=n_emp)
    job_category = emp_rng.choice(["Faculty", "Staff"], size=n_emp, p=[0.42, 0.58])
    division = emp_rng.choice(divisions, size=n_emp)
    still_employed = emp_rng.random(n_emp) < 0.86
    separation_year = np.where(
        still_employed,
        None,
        emp_rng.integers(hire_year + 1, 2026, size=n_emp).clip(2006, 2025),
    )
    hr_employees = pd.DataFrame(
        {
            "employee_id": [f"E{50000 + i}" for i in range(n_emp)],
            "division": division,
            "job_category": job_category,
            "hire_year": hire_year,
            "separation_year": separation_year,
            "fte": np.round(emp_rng.choice([1.0, 0.75, 0.5], size=n_emp, p=[0.85, 0.1, 0.05]), 2),
        }
    )

    fin_rng = np.random.default_rng(RNG_SEED + 2)
    rows = []
    for fy in range(2020, 2026):
        for div in divisions:
            base = fin_rng.normal(9_500_000, 2_200_000)
            growth = 1 + 0.03 * (fy - 2020)
            rows.append(
                {
                    "fiscal_year": fy,
                    "division": div,
                    "revenue_usd": max(round(base * growth * fin_rng.normal(1, 0.05)), 0),
                    "expenditure_usd": max(
                        round(base * growth * fin_rng.normal(0.94, 0.06)), 0
                    ),
                }
            )
    finance_budget = pd.DataFrame(rows)

    DATA_DIR.mkdir(exist_ok=True)
    sis_students.to_csv(DATA_DIR / "sis_students.csv", index=False)
    registrar_enrollment.to_csv(DATA_DIR / "registrar_enrollment.csv", index=False)
    financial_aid.to_csv(DATA_DIR / "financial_aid.csv", index=False)
    outcomes.to_csv(DATA_DIR / "outcomes.csv", index=False)
    hr_employees.to_csv(DATA_DIR / "hr_employees.csv", index=False)
    finance_budget.to_csv(DATA_DIR / "finance_budget.csv", index=False)

    print(f"Retention intercept calibrated to {intercept:.3f} -> rate = {retained_year2.mean():.4f}")
    print(f"Graduation intercept calibrated to {grad_intercept:.3f} -> rate = {graduated_6yr.mean():.4f}")
    print(f"Wrote 6 source tables to {DATA_DIR}")


if __name__ == "__main__":
    generate()
