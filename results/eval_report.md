| Suite | Check | Result | Detail |
|---|---|---|---|
| validator | sis_students:duplicate_primary_key | PASS | detected 30 rows (expected 25-35) |
| validator | sis_students:null_required_field:high_school_gpa | PASS | detected 90 rows (expected 80-100) |
| validator | registrar_enrollment:out_of_range:term_gpa_fall1 | PASS | detected 15 rows (expected 10-20) |
| validator | registrar_enrollment:negative_value:credit_hours_earned_fall1 | PASS | detected 7 rows (expected 3-10) |
| validator | financial_aid:orphaned_foreign_key:student_id | PASS | detected 12 rows (expected 8-16) |
| validator | financial_aid:negative_value:unmet_need_amount | PASS | detected 6 rows (expected 3-9) |
| validator | outcomes:missing_coverage:student_id | PASS | detected 20 rows (expected 15-25) |
| analyst | beats_naive_baseline_brier | PASS | model=0.1346 vs naive=0.1596 |
| analyst | train_test_auc_gap_reasonable | PASS | train=0.742 test=0.758 gap=-0.016 |
| analyst | auc_above_random | PASS | test AUC=0.758 (threshold 0.65) |
| analyst | correct_effect_direction:high_school_gpa | PASS | coef=0.992 (expected sign +), p=0.000 |
| analyst | correct_effect_direction:credit_hours_attempted_fall1 | PASS | coef=0.072 (expected sign +), p=0.000 |
| analyst | correct_effect_direction:term_gpa_fall1 | PASS | coef=1.161 (expected sign +), p=0.000 |
| analyst | correct_effect_direction:first_gen_flag | PASS | coef=-0.362 (expected sign -), p=0.000 |
| analyst | correct_effect_direction:housing_on_campus | PASS | coef=0.244 (expected sign +), p=0.003 |
| analyst | correct_effect_direction:pell_eligible | PASS | coef=-0.261 (expected sign -), p=0.031 |
| analyst | correct_effect_direction:unmet_need_amount_k | PASS | coef=-0.072 (expected sign -), p=0.007 |
| analyst | correct_effect_direction:advising_contacts_year1 | PASS | coef=0.088 (expected sign +), p=0.002 |
| analyst | correct_effect_direction:employed_hours_per_week | PASS | coef=-0.012 (expected sign -), p=0.020 |
| reporting | has_section:Overview | PASS | present |
| reporting | has_section:Key Findings | PASS | present |
| reporting | has_section:Data Quality Notes | PASS | present |
| reporting | has_section:Recommendations | PASS | present |
| reporting | has_section:Compliance Note | PASS | present |
| reporting | mentions_ferpa_compliance | PASS | FERPA cited |
| reporting | cites_concrete_auc_metric | PASS | looked for '0.758' |
| reporting | executive_readable_length | PASS | 464 words (target 250-1200) |
| reporting | no_generation_errors | PASS | clean |

**Overall: 28/28 checks passed (100%)**
- analyst: 100%
- reporting: 100%
- validator: 100%