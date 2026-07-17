| Table | Check | Severity | Rows | Detail |
|---|---|---|---|---|
| sis_students | duplicate_primary_key | auto_fixed | 30 | Kept first occurrence, dropped repeat rows for the same student_id. |
| sis_students | null_required_field:high_school_gpa | flagged | 90 | Imputed with cohort-year median for modeling; original nulls preserved in audit column. |
| registrar_enrollment | out_of_range:term_gpa_fall1 (expected 0-4.0) | quarantined | 15 | Likely unit-entry error (e.g. 40 vs 4.0); rows excluded from modeling, retained for review. |
| registrar_enrollment | negative_value:credit_hours_earned_fall1 | quarantined | 7 | Credit hours earned cannot be negative; rows excluded, flagged for source-system review. |
| financial_aid | orphaned_foreign_key:student_id | quarantined | 12 | student_id not present in SIS roster; likely bad extract join key or SIS lag. Excluded from integration. |
| financial_aid | negative_value:unmet_need_amount | auto_fixed | 6 | Negative values clipped to 0 (unmet need cannot be negative by definition). |
| outcomes | missing_coverage:student_id | flagged | 20 | Enrolled students in SIS with no outcome record; excluded from model training/eval, not imputed. |