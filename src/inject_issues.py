"""
Takes the clean generated source tables and writes "raw" versions with
deliberately injected data-quality issues -- standing in for the kind of
mess that shows up when pulling from real, siloed source systems (SIS,
Registrar, Financial Aid). This raw/*.csv data is what the pipeline and
the validator agent actually operate on; the clean tables in data/ are
kept as ground truth for scoring the validator agent's recall in evals.
"""
import numpy as np
import pandas as pd
from pathlib import Path

RNG_SEED = 7
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RAW_DIR = DATA_DIR / "raw"


def inject():
    rng = np.random.default_rng(RNG_SEED)
    RAW_DIR.mkdir(exist_ok=True)

    issue_log = []

    sis = pd.read_csv(DATA_DIR / "sis_students.csv")
    registrar = pd.read_csv(DATA_DIR / "registrar_enrollment.csv")
    aid = pd.read_csv(DATA_DIR / "financial_aid.csv")
    outcomes = pd.read_csv(DATA_DIR / "outcomes.csv")

    # 1. Null out high_school_gpa for a random 1.5% of SIS rows (missing data entry)
    idx = rng.choice(sis.index, size=int(0.015 * len(sis)), replace=False)
    sis.loc[idx, "high_school_gpa"] = np.nan
    issue_log.append(f"sis_students: nulled high_school_gpa on {len(idx)} rows")

    # 2. Duplicate 0.5% of SIS rows outright (double-loaded records)
    dup_idx = rng.choice(sis.index, size=max(int(0.005 * len(sis)), 1), replace=False)
    sis = pd.concat([sis, sis.loc[dup_idx]], ignore_index=True)
    issue_log.append(f"sis_students: duplicated {len(dup_idx)} rows")

    # 3. Out-of-range GPA values in registrar (data entry / unit errors, e.g. 40 instead of 4.0)
    bad_idx = rng.choice(registrar.index, size=15, replace=False)
    registrar.loc[bad_idx, "term_gpa_fall1"] = registrar.loc[bad_idx, "term_gpa_fall1"] * 10
    issue_log.append(f"registrar_enrollment: term_gpa_fall1 out of [0,4] range on {len(bad_idx)} rows")

    # 4. Negative credit hours earned (subtraction bug upstream)
    neg_idx = rng.choice(registrar.index, size=8, replace=False)
    registrar.loc[neg_idx, "credit_hours_earned_fall1"] = -abs(
        registrar.loc[neg_idx, "credit_hours_earned_fall1"]
    ) - 1
    issue_log.append(f"registrar_enrollment: negative credit_hours_earned_fall1 on {len(neg_idx)} rows")

    # 5. Orphaned financial_aid rows -- student_ids that don't exist in SIS (bad extract join key)
    ghost_ids = [f"S{999000 + i}" for i in range(12)]
    ghost_rows = aid.sample(12, random_state=RNG_SEED).copy()
    ghost_rows["student_id"] = ghost_ids
    aid = pd.concat([aid, ghost_rows], ignore_index=True)
    issue_log.append(f"financial_aid: {len(ghost_rows)} orphaned student_id rows with no SIS match")

    # 6. Missing outcomes for a handful of enrolled students (incomplete extract)
    drop_ids = rng.choice(outcomes["student_id"], size=20, replace=False)
    outcomes = outcomes[~outcomes["student_id"].isin(drop_ids)]
    issue_log.append(f"outcomes: {len(drop_ids)} enrolled students missing outcome records entirely")

    # 7. Unmet-need negative values (should never be negative)
    neg_need_idx = rng.choice(aid.index, size=6, replace=False)
    aid.loc[neg_need_idx, "unmet_need_amount"] = -abs(aid.loc[neg_need_idx, "unmet_need_amount"]) - 500
    issue_log.append(f"financial_aid: negative unmet_need_amount on {len(neg_need_idx)} rows")

    sis.to_csv(RAW_DIR / "sis_students.csv", index=False)
    registrar.to_csv(RAW_DIR / "registrar_enrollment.csv", index=False)
    aid.to_csv(RAW_DIR / "financial_aid.csv", index=False)
    outcomes.to_csv(RAW_DIR / "outcomes.csv", index=False)

    log_path = RAW_DIR / "injected_issues_ground_truth.txt"
    log_path.write_text("\n".join(issue_log) + "\n")
    print(f"Wrote raw (dirty) tables to {RAW_DIR}")
    print("\n".join(issue_log))


if __name__ == "__main__":
    inject()
