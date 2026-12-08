# Independent Raw Workbook Data Audit

## 1. Source Provenance & Integrity Verification
- **Raw Workbook**: `data_original/USDA _Dataset_Raw.xlsx` (5,444,361 bytes)
- **Pre/Post Read SHA-256**: `9BA438F75829A88D4C2AF8E06626AE95BCA3904C21AA2DB6A5A565E1E15475D4` (`hash_verified_unchanged = True`)
- **Midterm PDF SHA-256**: `677C25E559F83C338F045C2ABE39D94D7F840BF976B2A48EC3B3CEE20CDF4477` (unchanged)
- **Metadata Reporting Window**: `2025-09-08` to `2026-09-08` (`20250908-20260908`). Note: confirmed 2026 dates cover `2026-01-01` through `2026-09-07`; Month 9 Day 8 (`386` device-detail rows) is year-ambiguous and excluded from chronological splits.

## 2. Worksheet Inventory & Structural Separation
- **Total Device-Detail Rows**: `111,140` (`109,538` across 6 scoped pages + `1,602` in supplementary `Disaster Resources Page`).
- **Row-Level Reported Totals**: `30,014` rows isolated in `data_processed/reported_row_totals.parquet`.
- **Worksheet Grand Totals (Row 9)**: `31` rows isolated in `data_processed/grand_totals.csv`.

| Worksheet | Scope Status | Detail Rows | Row-7 Device Order | Row-Level Device vs Totals Mismatches |
| :--- | :--- | :---: | :--- | :---: |
| Homepage | scoped | 15,646 | desktop, mobile, tablet, smart tv | 1061 |
| Radio Page | scoped | 8,016 | desktop, mobile, tablet | 38 |
| Press Release Page | scoped | 4,491 | desktop, mobile, tablet, smart tv | 239 |
| Product of USA Page | scoped | 283 | desktop, mobile, tablet | 24 |
| Grants and Loans Page | scoped | 961 | mobile, desktop, tablet, smart tv | 108 |
| Veterans | scoped | 83 | mobile, desktop, tablet | 12 |
| Disaster Resources Page | supplementary | 534 | mobile, desktop, tablet | 54 |

## 3. Source-Reported Totals (Full Period, Unscreened — Row 9)

| Content Area | Scope | Source-Reported Sessions | Source-Reported Engaged | Engagement Rate | Avg Duration | Event Count | Exits |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Homepage | scoped | 5,601,783 | 3,228,166 | 57.63% | 228.0s | 88,731,501 | 4,096,700 |
| Radio | scoped | 6,800,531 | 1,275,511 | 18.76% | 24.9s | 23,815,238 | 6,801,597 |
| Press Releases | scoped | 488,848 | 241,708 | 49.44% | 198.4s | 2,564,593 | 365,775 |
| Product of USA | scoped | 22,129 | 11,321 | 51.16% | 148.5s | 186,437 | 18,197 |
| Grants and Loans | scoped | 376,884 | 283,660 | 75.26% | 110.1s | 1,491,264 | 166,708 |
| Veterans | scoped | 10,280 | 6,529 | 63.51% | 135.6s | 38,891 | 7,707 |
| Disaster Resources | supplementary | 22,212 | 17,961 | 80.86% | 94.1s | 67,359 | 9,816 |

## 4. Discrepancy Note: Detail Sums vs. Source-Reported Totals
- **Radio Page Figures**: Detail-row `Totals` sessions sum to **8,715,726** (`2,120,318` engaged, `24.33%`), whereas Source-Reported Row-9 Totals report **6,800,531** sessions (`1,275,511` engaged, `18.76%`).
- **Additive vs. Session Metrics**: Across **every** worksheet, `Event count` (`23,815,238` on Radio) and `Exits` (`6,801,597` on Radio) in detail rows match Source-Reported Totals **to the exact unit**, whereas `Sessions`, `Engaged sessions`, `Active users`, and `Total users` differ.
- **Discrepancy Interpretation**: Possible explanations include metric scope, aggregation, estimation, or export behavior. The available export does not establish the precise cause. Reported totals and detail-derived summaries are presented separately.
- **Usage Rule**: Use **Source-Reported Totals** for whole-period page-level unscreened summaries; use **Detail Cells** for subgroup/modeling splits without claiming summed page-associated sessions equal deduplicated site visits.

## 5. Quality Flags Summary
- **Zero-Activity Detail Cells**: `74,510` rows (isolated via `is_zero_activity`).
- **Malformed / Error Page Titles**: `316` device-detail rows (`�` UTF-8 replacement corruption or `Access denied | USDA`, including 11 rows on `Veterans` and 1 on `Product of USA`). Fixes the inherited midterm bug that flagged all 109,538 rows.
- **Ambiguous Boundary Dates (Month 9, Day 8)**: `386` detail rows flagged (`inferred_year = None`).
- **Duplicate `(sheet, month, day, country, path)` Tuples**: `261` row-total rows caused by distinct CMS HTML page titles; retained with provenance rather than blindly deleted.
