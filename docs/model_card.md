# Model Card: USDA.gov Group Engagement Random Forest Suite (`v2.0.0`)

- **Model Type**: Tuned `RandomForestRegressor` (primary continuous group engagement rate) and `RandomForestClassifier` (secondary high-engagement group indicator), compared against `Dummy` and `Ridge` / `LogisticRegression` baselines.
- **Intended Use**: Decision support for identifying aggregate page/device/geography segments with relatively low engagement rates so USDA UX teams can prioritize usability audits and milestone event instrumentation.
- **Out-of-Scope / Prohibited Uses**:
  - Must NOT be used to infer individual visitor demographics, veteran status, rural residence, or loan/grant eligibility.
  - Must NOT be interpreted as predicting individual task completion or application submission.
  - Must NOT be deployed for automated bot blocking (no IP/user-agent evidence).
- **Training & Evaluation Data**:
  - Scoped active cells (`sessions >= 10`, unambiguous `iso_date`) from `data_original/USDA _Dataset_Raw.xlsx` (`2025-09-08` to `2026-09-08`, with `2025-09-08`/`2026-09-08` excluded).
  - Chronological holdout: Train `2025-09-09` to `2026-06-26` (`26,791` cells); Untouched Test `2026-06-27` to `2026-09-07` (`8,812` cells).
- **Key Performance (Screened Test Set)**:
  - Regression MAE = `0.3192` (Session-weighted MAE = `0.1674`, Session-weighted R² = `0.0511`).
  - Classification ROC-AUC = `0.7001`, Balanced Accuracy = `0.6337`, Brier = `0.2185`.
- **Ethical & Measurement Caveats**: High engagement in GA4 (>10s, >=2 views, or >=1 event) can reflect either genuine interest or confused navigation; low engagement can reflect fast answer lookup (NNG, 2023).
