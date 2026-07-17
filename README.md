# Texas State Institutional Analytics — Retention Pipeline

A portfolio project built for the **Senior Data Analyst** posting (#2026635, Office of the
Associate Provost, Academic Affairs, Texas State University). It's an end-to-end analytics
pipeline — data integration, data quality validation, a logistic regression retention model,
and an automated executive briefing — implemented as three chained agents with an eval suite
that scores each one against ground truth, not vibes.

**No real student, employee, or financial records are used anywhere in this project.** See
[Data disclosure](#data-disclosure) below for exactly what's real and what's simulated.

**New to this repo, or new to Python/statistics?** Read **[ARCHITECTURE.md](ARCHITECTURE.md)**
first — a beginner-friendly, section-by-section walkthrough of every file, what each agent does,
where the data comes from, and a glossary of every statistical term used (logistic regression,
odds ratio, AUC, p-value, etc.).

## Why this exists

The posting asks candidates to "specifically address how they meet the required
qualifications." Rather than write about SQL and logistic regression in the abstract, this
repo *is* the demonstration — every required qualification maps to a specific, runnable piece
of it:

| Required qualification | Where it's demonstrated |
|---|---|
| Bachelor's in a related quantitative field | N/A — see resume/cover letter |
| 5 years progressively responsible experience in data analysis / decision support | N/A — see resume |
| Large, complex datasets, relational databases, data integrity issues | `src/agents/validator_agent.py` — 6 relational source tables, 7 categories of injected data-quality issues, all caught and handled |
| Communicate analytical findings to non-technical audiences | `src/agents/reporting_agent.py` → `results/executive_briefing.md` — a one-page, plain-language executive briefing generated from the model output |
| SQL and an analytical language/tool (Python) with logistic regression and predictive modeling, including model validation and interpretation | `src/agents/analyst_agent.py` — `statsmodels` logistic regression with odds ratios, 95% CIs, p-values, ROC-AUC, calibration curve, train/test validation |
| Manage competing deadlines across multiple projects | N/A — see resume |
| Collaborate with cross-functional teams | N/A — see resume |
| *(Preferred)* Enterprise reporting / BI tools, dashboard development | `src/make_charts.py` + `docs/index.html` — six charts, published as a live dashboard |
| *(Preferred)* Presenting findings to senior leadership, translating statistical uncertainty into decision guidance | `results/executive_briefing.md` explicitly separates "what we found" from "what to do about it" and flags the model as observational, not causal |
| *(Job duty)* Extracts, transforms, validates, integrates data from multiple university systems | `src/inject_issues.py` (simulates messy source extracts) → `validator_agent.py` (validates) → `integrate.py` (joins 4 source tables into one analytic file) |
| *(Job duty)* Ensures compliance with data privacy regulations, including FERPA | `reporting_agent.py` appends an explicit FERPA/aggregate-only compliance note to every generated briefing; see also [Data disclosure](#data-disclosure) |

## Architecture

```
data/raw/*.csv  (simulated messy extracts: SIS, Registrar, Financial Aid, Outcomes)
        │
        ▼
┌───────────────────┐   results/validation_report.md
│  Validator Agent   │──▶ flags/fixes/quarantines data-quality issues
└───────────────────┘
        │  cleaned tables
        ▼
┌───────────────────┐
│  integrate.py      │──▶ results/analytic_student_master.csv
└───────────────────┘
        │  one row per student
        ▼
┌───────────────────┐   results/model_metrics.json
│  Analyst Agent      │──▶ results/odds_ratios.csv
└───────────────────┘   logistic regression, ROC-AUC, calibration
        │  model + narrative
        ▼
┌───────────────────┐
│  Reporting Agent    │──▶ results/executive_briefing.md
└───────────────────┘
        │
        ▼
┌───────────────────┐
│  Eval Harness        │──▶ results/eval_report.md / .json
└───────────────────┘   28 automated checks against known ground truth
```

Each agent is a plain Python class with a `.run()` method — no agent framework dependency.
If `ANTHROPIC_API_KEY` is set, agents use Claude to turn structured findings into prose
(`src/agents/llm.py`); if not (the default — nothing in this repo requires an API key), every
agent falls back to a deterministic template, so the pipeline, tests, and evals behave
identically for anyone who clones it.

## Data disclosure

**Real, published figures** (via [IPEDS](https://nces.ed.gov/ipeds/reported-data/228459) /
[Data USA](https://datausa.io/profile/university/texas-state-university), retrieved July 2026)
used to calibrate the simulation:

- Total enrollment (2024): 40,674 (34,604 full-time / 6,070 part-time)
- First-year retention rate: 80%
- Six-year graduation rate: 55.3%
- Enrollment ethnicity shares: Hispanic/Latino 39.8%, White 36.5%, Black/African American 9.25%

**Everything else — every row, every student, every dollar amount** — is synthetically
generated (`src/generate_data.py`) with a fixed random seed. The data-generating process is a
hand-specified logistic model calibrated by bisection search to reproduce the real retention
and graduation rates above; feature effects (GPA, financial need, housing, advising contacts,
etc.) are informed assumptions grounded in published retention research, not measurements from
any real Texas State system. Values with no public source (overall gender split, financial aid
dollar amounts, advising contact counts, HR/finance figures) are explicitly flagged as
assumptions in code comments. No real individual's data was accessed, scraped, or used at any
point.

## Running it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python3 src/generate_data.py     # writes data/*.csv  (clean, ground-truth)
python3 src/inject_issues.py     # writes data/raw/*.csv (deliberately dirty)
python3 -m src.orchestrator      # runs validator -> integrate -> analyst -> reporting -> evals
python3 -m src.make_charts       # writes results/chart_*.png
```

Everything lands in `results/`. `python3 -m src.evals.eval_harness` re-runs just the eval
suite on its own.

## Eval results (last run)

28/28 automated checks pass across three suites:

- **Validator evals (7/7):** each of the 7 deliberately injected data-quality issue types
  (duplicate keys, nulls, out-of-range values, negative values, orphaned foreign keys, missing
  outcome coverage) is detected with a row count matching the known ground truth.
- **Analyst evals (12/12):** model beats the naive baseline Brier score, train/test AUC gap
  stays within a healthy range (no overfitting), and all 9 predictors recover the correct
  *sign* of effect at p<0.05 against the data-generating process's known ground truth.
- **Reporting evals (9/9):** the generated executive briefing has every required section,
  cites FERPA compliance language, cites a concrete AUC figure, and stays within an
  executive-readable length.

See `results/eval_report.md` for the full check-by-check table.

## Model results (last run)

- Logistic regression, first-to-second-year retention, n = 5,958 students
- Test ROC-AUC: **0.758** (train: 0.742 — small gap, not overfit)
- Brier score: 0.135 (beats naive baseline of 0.160)
- Strongest protective factors: fall-term GPA, high school GPA, on-campus housing
- Strongest risk factors: first-generation status, Pell eligibility, unmet financial need

Full odds ratios with 95% CIs: `results/odds_ratios.csv`. Plain-language interpretation:
`results/executive_briefing.md`.

## Repo structure

```
src/
  generate_data.py         synthetic data generator, calibrated to real IPEDS benchmarks
  inject_issues.py         injects known data-quality issues into raw extracts
  integrate.py             joins cleaned source tables into one analytic file
  make_charts.py           renders results/chart_*.png
  orchestrator.py          runs the full pipeline end to end
  agents/
    llm.py                 optional Claude narration, deterministic fallback
    validator_agent.py     data quality & integration validation
    analyst_agent.py       logistic regression model + validation + interpretation
    reporting_agent.py     executive briefing generation
  evals/
    eval_harness.py        28 automated checks against known ground truth
data/                      synthetic source tables (committed, so the repo is browsable without running anything)
results/                   all pipeline outputs (reports, charts, metrics; also committed)
docs/                      static site published via GitHub Pages
```

## Limitations

This is a demonstration on synthetic data, not a validated production model. In particular:
odds ratios describe association, not causation; the data-generating process was hand-specified
by the author, so the model "discovering" the correct effect directions is partly a check on
the pipeline's correctness rather than a novel empirical finding; and real institutional data
would require a formal FERPA-compliant data use agreement, IRB/IR office review, and
much more careful handling than a public GitHub repo.
