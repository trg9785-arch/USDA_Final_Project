"""Independent, read-only ingestion, auditing, and preparation of USDA GA4 workbook.

Separates device-level detail, row-level reported totals, and worksheet Row-9
grand totals; preserves Disaster Resources as supplementary scope; avoids
arbitrary year assignment on Month 9 Day 8; and avoids zero-imputation of missing values.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import openpyxl
import pandas as pd

from src.config import REPO_ROOT, load_config, resolve_path

METRIC_COLUMNS = [
    "Active users",
    "Total users",
    "Returning users",
    "Sessions",
    "Engaged sessions",
    "Views per session",
    "Average session duration",
    "Bounce rate",
    "Event count",
    "Exits",
]

SNAKE_METRIC_MAP = {
    "Active users": "active_users",
    "Total users": "total_users",
    "Returning users": "returning_users",
    "Sessions": "sessions",
    "Engaged sessions": "engaged_sessions",
    "Views per session": "views_per_session",
    "Average session duration": "average_session_duration",
    "Bounce rate": "reported_bounce_rate",
    "Event count": "event_count",
    "Exits": "exits",
}

CONTENT_AREA_LABELS = {
    "Homepage": "Homepage",
    "Press Release Page": "Press Releases",
    "Radio Page": "Radio",
    "Product of USA Page": "Product of USA",
    "Grants and Loans Page": "Grants and Loans",
    "Veterans": "Veterans",
    "Disaster Resources Page": "Disaster Resources",
}


def compute_sha256(path: Path) -> str:
    """Compute uppercase SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def parse_optional_float(val: Any) -> float:
    """Convert numeric cell to float; preserve missing/invalid as NaN (never 0)."""
    if val is None:
        return float("nan")
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).strip()
    if s == "" or s.lower() in {"na", "n/a", "null", "none", "nan", "--"}:
        return float("nan")
    try:
        return float(s)
    except ValueError:
        return float("nan")


def infer_calendar_date(month_val: Any, day_val: Any) -> dict[str, Any]:
    """Infer year and ISO date only when uniquely supported by 20250908-20260908 window.

    - Months 10-12 -> 2025
    - Months 1-8 -> 2026
    - Month 9, Days 9-30 -> 2025
    - Month 9, Days 1-7 -> 2026
    - Month 9, Day 8 -> ambiguous (None), excluded from chronological splits
    """
    try:
        month = int(float(month_val))
        day = int(float(day_val))
    except (TypeError, ValueError):
        return {
            "month": None,
            "day": None,
            "inferred_year": None,
            "is_ambiguous_date": True,
            "is_invalid_calendar_date": True,
            "iso_date": None,
            "is_2026_confirmed": False,
            "day_of_week": None,
            "is_weekend": None,
        }

    if month in (10, 11, 12):
        year: int | None = 2025
        ambiguous = False
    elif month in (1, 2, 3, 4, 5, 6, 7, 8):
        year = 2026
        ambiguous = False
    elif month == 9:
        if day >= 9:
            year = 2025
            ambiguous = False
        elif 1 <= day <= 7:
            year = 2026
            ambiguous = False
        else:
            year = None
            ambiguous = True
    else:
        return {
            "month": month,
            "day": day,
            "inferred_year": None,
            "is_ambiguous_date": True,
            "is_invalid_calendar_date": True,
            "iso_date": None,
            "is_2026_confirmed": False,
            "day_of_week": None,
            "is_weekend": None,
        }

    if year is None:
        return {
            "month": month,
            "day": day,
            "inferred_year": None,
            "is_ambiguous_date": True,
            "is_invalid_calendar_date": False,
            "iso_date": None,
            "is_2026_confirmed": False,
            "day_of_week": None,
            "is_weekend": None,
        }

    try:
        parsed = dt.date(year, month, day)
        return {
            "month": month,
            "day": day,
            "inferred_year": year,
            "is_ambiguous_date": False,
            "is_invalid_calendar_date": False,
            "iso_date": parsed.isoformat(),
            "is_2026_confirmed": year == 2026,
            "day_of_week": parsed.strftime("%A"),
            "is_weekend": parsed.weekday() >= 5,
        }
    except ValueError:
        return {
            "month": month,
            "day": day,
            "inferred_year": year,
            "is_ambiguous_date": False,
            "is_invalid_calendar_date": True,
            "iso_date": None,
            "is_2026_confirmed": False,
            "day_of_week": None,
            "is_weekend": None,
        }


def classify_page_title_issue(title: Any) -> tuple[bool, str]:
    """Detect genuinely malformed or error page titles (avoiding empty-string bugs)."""
    if title is None:
        return True, "missing_title"
    s = str(title).strip()
    if s == "":
        return True, "blank_title"
    if "\ufffd" in s:
        return True, "encoding_replacement_char"
    if "access denied" in s.lower():
        return True, "access_denied_title"
    return False, "ok"


def parse_sheet_headers(row7: list[Any], row8: list[Any]) -> dict[str, dict[str, int]]:
    """Dynamically map device/Totals blocks and metric column indices from rows 7 & 8."""
    mapping: dict[str, dict[str, int]] = {}
    current_block: str | None = None
    max_len = max(len(row7), len(row8))
    for idx in range(5, max_len):
        r7 = row7[idx] if idx < len(row7) else None
        r8 = row8[idx] if idx < len(row8) else None
        if r7 is not None and str(r7).strip() != "":
            current_block = str(r7).strip()
        if current_block and r8 is not None and str(r8).strip() != "":
            metric_name = str(r8).strip()
            mapping.setdefault(current_block, {})[metric_name] = idx
    return mapping


@dataclass
class PreparedTables:
    device_detail: pd.DataFrame
    reported_row_totals: pd.DataFrame
    grand_totals: pd.DataFrame
    quality_flags: pd.DataFrame
    data_dictionary: pd.DataFrame
    transformation_log: dict[str, Any]


def build_data_dictionary() -> pd.DataFrame:
    """Create complete data dictionary covering all prepared layers."""
    rows = [
        ("record_id", "Provenance", "string", "Unique identifier: <source_sheet>__row<excel_row>__<device_category>"),
        ("source_sheet", "Provenance", "string", "Original worksheet name in data_original/USDA _Dataset_Raw.xlsx"),
        ("content_area", "Normalized", "string", "Clean business name for content area (e.g., Grants and Loans)"),
        ("scope_status", "Scope", "string", "'scoped' for the 6 core pages; 'supplementary' for Disaster Resources Page"),
        ("source_excel_row", "Provenance", "integer", "1-based row number in the raw Excel worksheet (Row 9 = grand total; >=10 = detail)"),
        ("page_title", "Dimension", "string", "Original GA4 HTML page title string"),
        ("month", "Dimension", "integer", "Original calendar month (1-12) without fabricated year"),
        ("day", "Dimension", "integer", "Original calendar day of month (1-31)"),
        ("inferred_year", "Derived Date", "integer/null", "2025 or 2026 where uniquely determined by 20250908-20260908 window; null for Sept 8"),
        ("iso_date", "Derived Date", "string/null", "Validated YYYY-MM-DD date when unambiguous and valid; null otherwise"),
        ("is_ambiguous_date", "Quality Flag", "boolean", "True when Month=9 and Day=8 (touches both 2025-09-08 and 2026-09-08)"),
        ("is_2026_confirmed", "Derived Date", "boolean", "True only when inferred_year == 2026 and date is unambiguous"),
        ("country", "Dimension", "string", "GA4 country dimension reported for the aggregate cell"),
        ("page_path_raw", "Dimension", "string", "Original Page path + query string from raw workbook"),
        ("device_category", "Dimension", "string", "Device block mapped dynamically from Row 7 (desktop, mobile, tablet, smart tv)"),
        ("active_users", "Metric (Non-Additive)", "float", "GA4 Active users within cell; CANNOT be summed across dates/pages/countries"),
        ("total_users", "Metric (Non-Additive)", "float", "GA4 Total users within cell; CANNOT be summed across dates/pages/countries"),
        ("returning_users", "Metric (Non-Additive)", "float", "GA4 Returning users within cell; CANNOT be summed across groups"),
        ("sessions", "Metric (Page-Associated)", "float", "GA4 Sessions in cell; additive within a single page-device slice, not deduplicated across pages"),
        ("engaged_sessions", "Metric", "float", "GA4 Engaged sessions (>10s, >=2 views, or >=1 key event)"),
        ("views_per_session", "Metric (Ratio)", "float", "GA4 reported views per session"),
        ("average_session_duration", "Metric (Duration)", "float", "GA4 reported average session duration in seconds (NOT time on page)"),
        ("reported_bounce_rate", "Metric (Ratio)", "float", "GA4 reported bounce rate (1 - engagement rate)"),
        ("derived_engagement_rate", "Derived Metric", "float", "engaged_sessions / sessions when sessions > 0; NaN when sessions == 0"),
        ("derived_bounce_rate", "Derived Metric", "float", "1 - derived_engagement_rate when defined; NaN otherwise"),
        ("event_count", "Metric (Additive)", "float", "GA4 total events recorded for the cell"),
        ("exits", "Metric (Additive)", "float", "GA4 total session exits on the page"),
        ("is_malformed_title", "Quality Flag", "boolean", "True for blank, replacement-char corrupted, or Access Denied page titles"),
        ("is_zero_activity", "Quality Flag", "boolean", "True when sessions, engaged_sessions, event_count, and exits are all 0"),
        ("has_missing_metric", "Quality Flag", "boolean", "True when any core metric is missing/unparseable in the raw cell"),
        ("is_engaged_gt_sessions", "Quality Flag", "boolean", "True when engaged_sessions > sessions (anomalous GA4 cardinality rounding)"),
        ("has_device_total_mismatch", "Quality Flag", "boolean", "True when sum of device sessions on the row differs from row-level Totals sessions"),
        ("is_duplicate_dim_tuple", "Quality Flag", "boolean", "True when multiple detail rows share (source_sheet, month, day, country, page_path_raw)"),
    ]
    return pd.DataFrame(rows, columns=["field_name", "layer", "data_type", "description"])


def prepare_all_tables(cfg: dict[str, Any] | None = None) -> PreparedTables:
    """Read raw workbook in read-only mode and produce separated, validated tables."""
    cfg = cfg or load_config()
    raw_path = resolve_path(cfg["paths"]["raw_workbook"])
    expected_sha = cfg["source_integrity"]["raw_workbook_sha256"]
    pre_sha = compute_sha256(raw_path)
    if pre_sha != expected_sha:
        raise ValueError(f"Raw workbook SHA-256 mismatch before read: {pre_sha} != {expected_sha}")

    scoped_set = set(cfg["sheets"]["scoped"])
    supp_set = set(cfg["sheets"]["supplementary"])

    wb = openpyxl.load_workbook(raw_path, read_only=True, data_only=True)

    detail_records: list[dict[str, Any]] = []
    row_total_records: list[dict[str, Any]] = []
    grand_total_records: list[dict[str, Any]] = []
    sheet_audit_summary: list[dict[str, Any]] = []

    for sheet_name in wb.sheetnames:
        ws = wb[sheet_name]
        if sheet_name in scoped_set:
            scope_status = "scoped"
        elif sheet_name in supp_set:
            scope_status = "supplementary"
        else:
            scope_status = "other"

        content_area = CONTENT_AREA_LABELS.get(sheet_name, sheet_name)
        rows_iter = ws.iter_rows(values_only=True)
        header_rows: list[list[Any]] = []
        for _ in range(9):
            try:
                header_rows.append(list(next(rows_iter)))
            except StopIteration:
                break

        row7 = header_rows[6] if len(header_rows) > 6 else []
        row8 = header_rows[7] if len(header_rows) > 7 else []
        row9 = header_rows[8] if len(header_rows) > 8 else []
        block_map = parse_sheet_headers(row7, row8)
        device_blocks = [b for b in block_map if b.lower() != "totals"]

        # Extract Row 9 Grand Totals per block
        for block_name, cols in block_map.items():
            gt_rec: dict[str, Any] = {
                "source_sheet": sheet_name,
                "content_area": content_area,
                "scope_status": scope_status,
                "source_excel_row": 9,
                "device_category": block_name.lower() if block_name.lower() != "totals" else "Totals",
                "record_type": "worksheet_grand_total",
            }
            for orig_m, snake_m in SNAKE_METRIC_MAP.items():
                val = row9[cols[orig_m]] if orig_m in cols and cols[orig_m] < len(row9) else None
                gt_rec[snake_m] = parse_optional_float(val)
            sess = gt_rec.get("sessions", float("nan"))
            eng = gt_rec.get("engaged_sessions", float("nan"))
            gt_rec["derived_engagement_rate"] = eng / sess if pd.notna(sess) and sess > 0 and pd.notna(eng) else float("nan")
            gt_rec["derived_bounce_rate"] = (
                1.0 - gt_rec["derived_engagement_rate"]
                if pd.notna(gt_rec["derived_engagement_rate"])
                else float("nan")
            )
            grand_total_records.append(gt_rec)

        detail_row_count = 0
        row_mismatch_count = 0

        for excel_row_idx, raw_row in enumerate(rows_iter, start=10):
            if all(v is None for v in raw_row):
                continue
            detail_row_count += 1

            page_title = raw_row[0] if len(raw_row) > 0 else None
            month_val = raw_row[1] if len(raw_row) > 1 else None
            day_val = raw_row[2] if len(raw_row) > 2 else None
            country = str(raw_row[3]).strip() if len(raw_row) > 3 and raw_row[3] is not None else None
            page_path_raw = str(raw_row[4]).strip() if len(raw_row) > 4 and raw_row[4] is not None else None

            date_info = infer_calendar_date(month_val, day_val)
            is_malformed_title, title_issue_reason = classify_page_title_issue(page_title)

            # Parse Totals block for this row
            tot_cols = block_map.get("Totals", {})
            tot_metrics: dict[str, float] = {}
            for orig_m, snake_m in SNAKE_METRIC_MAP.items():
                val = raw_row[tot_cols[orig_m]] if orig_m in tot_cols and tot_cols[orig_m] < len(raw_row) else None
                tot_metrics[snake_m] = parse_optional_float(val)

            # Sum device sessions for mismatch check
            device_sess_values: list[float] = []
            for dev in device_blocks:
                d_cols = block_map[dev]
                s_val = raw_row[d_cols["Sessions"]] if "Sessions" in d_cols and d_cols["Sessions"] < len(raw_row) else None
                parsed_s = parse_optional_float(s_val)
                if pd.notna(parsed_s):
                    device_sess_values.append(parsed_s)
            sum_dev_sess = float(sum(device_sess_values)) if device_sess_values else float("nan")
            tot_s = tot_metrics.get("sessions", float("nan"))
            has_mismatch = (
                pd.notna(sum_dev_sess)
                and pd.notna(tot_s)
                and abs(sum_dev_sess - tot_s) > 1e-6
            )
            if has_mismatch:
                row_mismatch_count += 1

            tot_eng = tot_metrics.get("engaged_sessions", float("nan"))
            tot_eng_rate = tot_eng / tot_s if pd.notna(tot_s) and tot_s > 0 and pd.notna(tot_eng) else float("nan")

            row_total_records.append(
                {
                    "row_key": f"{sheet_name}__row{excel_row_idx}",
                    "source_sheet": sheet_name,
                    "content_area": content_area,
                    "scope_status": scope_status,
                    "source_excel_row": excel_row_idx,
                    "page_title": "" if page_title is None else str(page_title),
                    **date_info,
                    "country": country,
                    "page_path_raw": page_path_raw,
                    **tot_metrics,
                    "sum_device_sessions": sum_dev_sess,
                    "device_vs_total_session_diff": (
                        sum_dev_sess - tot_s if pd.notna(sum_dev_sess) and pd.notna(tot_s) else float("nan")
                    ),
                    "has_device_total_mismatch": has_mismatch,
                    "derived_engagement_rate": tot_eng_rate,
                    "derived_bounce_rate": 1.0 - tot_eng_rate if pd.notna(tot_eng_rate) else float("nan"),
                    "is_malformed_title": is_malformed_title,
                    "title_issue_reason": title_issue_reason,
                }
            )

            # Unpivot each device category cleanly
            for dev in device_blocks:
                d_cols = block_map[dev]
                dev_norm = dev.lower()
                d_metrics: dict[str, float] = {}
                for orig_m, snake_m in SNAKE_METRIC_MAP.items():
                    val = raw_row[d_cols[orig_m]] if orig_m in d_cols and d_cols[orig_m] < len(raw_row) else None
                    d_metrics[snake_m] = parse_optional_float(val)

                s = d_metrics["sessions"]
                e = d_metrics["engaged_sessions"]
                ev = d_metrics["event_count"]
                ex = d_metrics["exits"]
                tu = d_metrics["total_users"]
                ru = d_metrics["returning_users"]

                has_missing = any(pd.isna(d_metrics[m]) for m in SNAKE_METRIC_MAP.values())
                is_zero = (
                    pd.notna(s) and s == 0.0
                    and pd.notna(e) and e == 0.0
                    and pd.notna(ev) and ev == 0.0
                    and pd.notna(ex) and ex == 0.0
                )
                is_negative = any(pd.notna(v) and v < 0 for v in d_metrics.values())
                is_eng_gt_sess = pd.notna(s) and pd.notna(e) and e > s
                is_ret_gt_tot = pd.notna(tu) and pd.notna(ru) and ru > tu
                eng_rate = e / s if pd.notna(s) and s > 0 and pd.notna(e) else float("nan")
                bounce_rate = 1.0 - eng_rate if pd.notna(eng_rate) else float("nan")

                detail_records.append(
                    {
                        "record_id": f"{sheet_name}__row{excel_row_idx}__{dev_norm}",
                        "row_key": f"{sheet_name}__row{excel_row_idx}",
                        "source_sheet": sheet_name,
                        "content_area": content_area,
                        "scope_status": scope_status,
                        "source_excel_row": excel_row_idx,
                        "page_title": "" if page_title is None else str(page_title),
                        **date_info,
                        "country": country,
                        "page_path_raw": page_path_raw,
                        "device_category": dev_norm,
                        **d_metrics,
                        "derived_engagement_rate": eng_rate,
                        "derived_bounce_rate": bounce_rate,
                        "is_malformed_title": is_malformed_title,
                        "title_issue_reason": title_issue_reason,
                        "is_zero_activity": is_zero,
                        "has_missing_metric": has_missing,
                        "is_negative_metric": is_negative,
                        "is_engaged_gt_sessions": is_eng_gt_sess,
                        "is_returning_gt_total_users": is_ret_gt_tot,
                        "has_device_total_mismatch": has_mismatch,
                    }
                )

        sheet_audit_summary.append(
            {
                "source_sheet": sheet_name,
                "content_area": content_area,
                "scope_status": scope_status,
                "detail_rows": detail_row_count,
                "device_blocks": device_blocks,
                "row_device_vs_totals_mismatches": row_mismatch_count,
            }
        )

    wb.close()
    post_sha = compute_sha256(raw_path)
    if post_sha != expected_sha:
        raise ValueError(f"Raw workbook SHA-256 changed after read: {post_sha} != {expected_sha}")

    df_detail = pd.DataFrame(detail_records)
    df_totals = pd.DataFrame(row_total_records)
    df_grand = pd.DataFrame(grand_total_records)

    # Identify duplicate (source_sheet, month, day, country, page_path_raw) tuples due to CMS page titles
    dup_mask_totals = df_totals.duplicated(
        subset=["source_sheet", "month", "day", "country", "page_path_raw"], keep=False
    )
    df_totals["is_duplicate_dim_tuple"] = dup_mask_totals
    dup_row_keys = set(df_totals.loc[dup_mask_totals, "row_key"])
    df_detail["is_duplicate_dim_tuple"] = df_detail["row_key"].isin(dup_row_keys)

    # Separate quality flags table referencing record_id
    flag_cols = [
        "record_id",
        "row_key",
        "source_sheet",
        "scope_status",
        "device_category",
        "is_ambiguous_date",
        "is_invalid_calendar_date",
        "is_malformed_title",
        "title_issue_reason",
        "is_zero_activity",
        "has_missing_metric",
        "is_negative_metric",
        "is_engaged_gt_sessions",
        "is_returning_gt_total_users",
        "has_device_total_mismatch",
        "is_duplicate_dim_tuple",
    ]
    df_flags = df_detail[flag_cols].copy()

    # Build transformation log
    transformation_log = {
        "source_file": str(raw_path.relative_to(REPO_ROOT)),
        "source_size_bytes": raw_path.stat().st_size,
        "pre_read_sha256": pre_sha,
        "post_read_sha256": post_sha,
        "hash_verified_unchanged": pre_sha == post_sha == expected_sha,
        "total_device_detail_rows": int(len(df_detail)),
        "total_reported_row_totals": int(len(df_totals)),
        "total_grand_total_rows": int(len(df_grand)),
        "scoped_device_detail_rows": int((df_detail["scope_status"] == "scoped").sum()),
        "supplementary_device_detail_rows": int((df_detail["scope_status"] == "supplementary").sum()),
        "ambiguous_sept8_detail_rows": int(df_detail["is_ambiguous_date"].sum()),
        "zero_activity_detail_rows": int(df_detail["is_zero_activity"].sum()),
        "malformed_title_detail_rows": int(df_detail["is_malformed_title"].sum()),
        "engaged_gt_sessions_rows": int(df_detail["is_engaged_gt_sessions"].sum()),
        "duplicate_dim_tuple_row_totals": int(dup_mask_totals.sum()),
        "sheets": sheet_audit_summary,
    }

    return PreparedTables(
        device_detail=df_detail,
        reported_row_totals=df_totals,
        grand_totals=df_grand,
        quality_flags=df_flags,
        data_dictionary=build_data_dictionary(),
        transformation_log=transformation_log,
    )


def save_prepared_tables(tables: PreparedTables, out_dir: Path | None = None) -> dict[str, Path]:
    """Persist prepared tables cleanly as Parquet/CSV/JSON under data_processed/."""
    target_dir = out_dir or resolve_path("data_processed")
    target_dir.mkdir(parents=True, exist_ok=True)

    paths: dict[str, Path] = {}

    p_det_pq = target_dir / "device_detail.parquet"
    p_det_csv = target_dir / "device_detail.csv"
    tables.device_detail.to_parquet(p_det_pq, index=False)
    tables.device_detail.to_csv(p_det_csv, index=False)
    paths["device_detail_parquet"] = p_det_pq
    paths["device_detail_csv"] = p_det_csv

    p_tot_pq = target_dir / "reported_row_totals.parquet"
    p_tot_csv = target_dir / "reported_row_totals.csv"
    tables.reported_row_totals.to_parquet(p_tot_pq, index=False)
    tables.reported_row_totals.to_csv(p_tot_csv, index=False)
    paths["reported_row_totals_parquet"] = p_tot_pq
    paths["reported_row_totals_csv"] = p_tot_csv

    p_gt = target_dir / "grand_totals.csv"
    tables.grand_totals.to_csv(p_gt, index=False)
    paths["grand_totals_csv"] = p_gt

    p_qf = target_dir / "quality_flags.parquet"
    tables.quality_flags.to_parquet(p_qf, index=False)
    paths["quality_flags_parquet"] = p_qf

    p_dd = target_dir / "data_dictionary.csv"
    tables.data_dictionary.to_csv(p_dd, index=False)
    paths["data_dictionary_csv"] = p_dd

    p_log = target_dir / "transformation_log.json"
    p_log.write_text(json.dumps(tables.transformation_log, indent=2), encoding="utf-8")
    paths["transformation_log_json"] = p_log

    return paths
