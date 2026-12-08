# USDA.gov Digital Self-Service & Traffic Quality Analytics

**Course**: QM 389 Final Project (Group 2)  
**Team**: Riley Gross, Preston Fisher, Advik Bablani, Grant Moreland  
**Presentation Date**: December 10, 2026 (20-minute briefing + 5-minute Q&A)

---

## Project Overview

This repository extends Group 2's midterm briefing into a complete, reproducible analytics, machine-learning, and interactive decision-support platform for **USDA.gov**, covering two connected analytical layers:

1. **System-Wide Descriptive Layer (GSA Digital Analytics Program)**: Ingests 66 official public snapshots from `analytics.usa.gov/agriculture` (`data_external/`), documenting participating USDA domain volume (`30.26M` 30-day sessions ending Dec 5, 2026; `17.37%` engagement; `usda.gov` = `4.2%` of top-30 domain visits), 90-day device composition (`84.1%` desktop), and exact historical API gaps (`api.data.gov` key required for multi-month 2026 history).
2. **Scoped Predictive & Self-Service Layer (GA4 Workbook)**: Audits and prepares all 7 worksheets of `data_original/USDA _Dataset_Raw.xlsx` (`2025-09-08` to `2026-09-08`, confirmed 2026 subset `Jan 1 – Sep 7, 2026`), preserving **Disaster Resources Page** as `supplementary` content alongside the six required scoped pages (`Homepage`, `Press Releases`, `Radio`, `Product of USA`, `Grants and Loans`, `Veterans`).

---

## Key Verified Findings & Methodological Guardrails

- **Source Protection**: `data_original/USDA _Dataset_Raw.xlsx` (SHA-256 `9BA438F75829A88D4C2AF8E06626AE95BCA3904C21AA2DB6A5A565E1E15475D4`) and `reference/submitted_midterm/QM 389 Group Project Midterm.pdf` remain strictly read-only and unchanged.
- **Data Audit & Midterm Corrections**:
  - Separated `111,140` device-detail rows, `30,014` row-level totals, and `31` Row-9 grand totals (`data_processed/`).
  - Reconciled Radio detail sum (`8,715,726` sessions) vs. Row-9 Grand Total (`6,800,531` sessions): additive metrics (`Event count = 23,815,238`; `Exits = 6,801,597`) match identically, proving the session gap stems from GA4 cross-bucket session deduplication.
  - Fixed inherited title-check bug (`316` genuinely malformed/error titles vs. `109,538` in midterm) and corrected midterm Radio error (raw US Radio engagement is `10.99%`, not `58.6%`).
  - Excluded `386` year-ambiguous Month 9 Day 8 detail rows from chronological splits.
- **Traffic-Quality Screening**: Multi-signal rule-based screening (no country-only or duration-only rules) + training-fitted `IsolationForest` comparison. Baseline flags `115` cells (`4,281,371` sessions, including Singapore, China, and `22` US `<5s` Radio burst cells), raising scoped engagement from `38.20%` to `44.39%`. Flagged cells represent *suspected automated/anomalous groups*, never confirmed bots.
- **Tuned Random Forest (Zero Leakage)**: Strictly arrival-time ($t_0$) predictors evaluated on untouched chronological holdout (`2026-06-27`–`2026-09-07`, `8,812` screened cells). Tuned RF achieves `MAE = 0.3192` (`R² = 0.1135`, weighted `MAE = 0.1674`) vs. Dummy (`0.3584`) and Ridge (`0.3276`), and `ROC-AUC = 0.7001` (`PR-AUC = 0.6027`, `Brier = 0.2185`) vs. Logistic (`0.6951`) and Dummy (`0.5000`). Top drivers: `content_area`, `country_grouped`, and `device_category`.
- **Unmet Source-Data Requirements**: No individual clickstreams or conversion events exist (engagement != task completion); no server/CDN logs exist to confirm bots; full-year 2026 historical DAP series require an `api.data.gov` key; live LLM chat requires configuring an API key in `.streamlit/secrets.toml`.

---

## Repository Structure

```text
USDA_Final_Project/
├── app.py                              # Streamlit entrypoint (8 interactive views A-H)
├── requirements.txt                    # Pinned Streamlit Cloud runtime dependencies
├── requirements-dev.txt                # Offline build, charting, DOCX, and pytest deps
├── .streamlit/
│   ├── config.toml                     # Purdue-inspired light executive theme
│   └── secrets.toml.example            # Placeholder API credential template (no secrets)
├── config/project.yaml                 # Centralized paths, hashes, scope, and parameters
├── src/                                # Core modular Python package
├── scripts/                            # Reproducible offline audit, prep, ML, and doc builders
├── tests/                              # Automated unit, leakage, model, chatbot, and AppTest suite
├── data_original/                      # Read-only raw source workbook (git-ignored)
├── data_external/                      # Downloaded GSA DAP USDA snapshots & provenance manifest
├── data_processed/                     # Separated Parquet/CSV/JSON tables & working Excel summary
├── models/                             # Saved joblib pipelines (loaded without refit by app.py)
├── outputs/                            # Metrics, rankings, profiles, friction map, roadmap, charts, audits
├── research/                           # Verified APA 7 references and evidence matrix
├── docs/                               # Booklet DOCX/PDF, Model Card, Deployment & Migration logs
├── presentation/                       # 13-slide blueprint, 3-min demo script, 5-min Q&A prep
├── submission/                         # Curated submission package & Google Drive checklist
└── reference/                          # Read-only midterm PDF and reference archive
```

---

## Reproducible Build & Run Commands

```powershell
# 1. Create and activate fresh Python 3.13 virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install pinned dependencies
pip install -r requirements-dev.txt

# 3. Audit raw workbook (read-only) and prepare separated data tables
python -m scripts.prepare_data

# 4. (Optional) Refresh GSA DAP public snapshots
python -m scripts.fetch_dap_data

# 5. Run traffic-quality screening and Random Forest tuning/validation
python -m scripts.train_models

# 6. Build profiles, content-friction map, roadmap, publication charts, and reports
python -m scripts.build_outputs

# 7. Run automated tests
python -m pytest -v

# 8. Launch local Streamlit app
python -m streamlit run app.py
```

For Streamlit Community Cloud deployment and LLM API key setup, see [`docs/deployment_guide.md`](docs/deployment_guide.md).
