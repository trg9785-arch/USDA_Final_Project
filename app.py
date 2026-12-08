"""USDA.gov Digital Self-Service & Traffic Quality Analytics — Streamlit Application."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.chatbot import SUGGESTED_QUESTIONS, ask_strategic_assistant, get_llm_config
from src.config import load_config, resolve_path
from src.dap_loader import get_dap_coverage_status, load_dap_manifest, load_dap_report_json
from src.modeling import ALL_MODEL_INPUT_COLS

st.set_page_config(
    page_title="USDA.gov Digital Self-Service Analytics | Group 2",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

PURDUE_GOLD = "#9D844B"
PURDUE_GOLD_LIGHT = "#CEB888"
PURDUE_BLACK = "#1A1A1A"
SLATE = "#475569"
TEAL = "#0F766E"


@st.cache_data(show_spinner=False)
def load_app_data() -> dict[str, Any]:
    """Load precomputed, validated analytical tables (never retrains on rerun)."""
    cfg = load_config()
    df_detail = pd.read_parquet(resolve_path("data_processed/device_detail.parquet"))
    screen_df = pd.read_parquet(resolve_path("data_processed/traffic_screening_flags.parquet"))
    merged = df_detail.merge(
        screen_df[
            [
                "record_id",
                "screening_label",
                "is_suspected_automated",
                "rule_reasons",
                "volume_robust_z",
                "if_anomaly_score",
                "is_if_anomaly",
            ]
        ],
        on="record_id",
        how="left",
    )
    grand_totals = pd.read_csv(resolve_path("data_processed/grand_totals.csv"))
    data_dict = pd.read_csv(resolve_path("data_processed/data_dictionary.csv"))
    tlog = json.loads(resolve_path("data_processed/transformation_log.json").read_text(encoding="utf-8"))
    scr_impact = json.loads(resolve_path("outputs/traffic_screening_impact.json").read_text(encoding="utf-8"))
    metrics = json.loads(resolve_path("outputs/modeling_metrics.json").read_text(encoding="utf-8"))
    drivers = pd.read_csv(resolve_path("outputs/driver_rankings.csv"))
    profiles = pd.read_csv(resolve_path("outputs/profile_summary.csv"))
    friction = pd.read_csv(resolve_path("outputs/content_friction_map.csv"))
    roadmap = pd.read_csv(resolve_path("outputs/recommendation_roadmap.csv"))
    test_preds = pd.read_parquet(resolve_path("data_processed/test_predictions.parquet"))

    return {
        "cfg": cfg,
        "detail": merged,
        "grand_totals": grand_totals,
        "data_dictionary": data_dict,
        "tlog": tlog,
        "scr_impact": scr_impact,
        "metrics": metrics,
        "drivers": drivers,
        "profiles": profiles,
        "friction": friction,
        "roadmap": roadmap,
        "test_preds": test_preds,
    }


@st.cache_resource(show_spinner=False)
def load_trusted_models() -> dict[str, Any]:
    """Load pre-trained project model bundle from models/ (never loads user uploads)."""
    model_path = resolve_path("models/usda_engagement_models.joblib")
    return joblib.load(model_path)


def safe_rate(engaged: float, sessions: float) -> float | None:
    if sessions is None or pd.isna(sessions) or sessions <= 0 or pd.isna(engaged):
        return None
    return float(engaged / sessions)


def fmt_pct(val: float | None, decimals: int = 1) -> str:
    if val is None or pd.isna(val):
        return "Unavailable"
    return f"{val * 100:.{decimals}f}%"


def render_sidebar(data: dict[str, Any], model_bundle: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    st.sidebar.markdown(
        f"""
        <div style="border-left: 4px solid {PURDUE_GOLD}; padding-left: 10px; margin-bottom: 12px;">
            <div style="font-size: 0.85rem; color: {SLATE}; font-weight: 600;">QM 389 • GROUP 2</div>
            <div style="font-size: 1.15rem; font-weight: 700; color: {PURDUE_BLACK};">USDA.gov Analytics</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    views = [
        "A. Executive Overview",
        "B. USDA-Wide Overview (GSA DAP)",
        "C. Traffic Quality & Bot Screening",
        "D. Predictive Drivers & Validation",
        "E. Profiles & Service Actions",
        "F. Content Friction Map & Roadmap",
        "G. Strategic AI Assistant",
        "H. Methods, Model Card & Sources",
    ]
    qp_view = str(st.query_params.get("view", "")).strip().upper()
    default_idx = next((i for i, v in enumerate(views) if qp_view and v.startswith(f"{qp_view}.")), 0)
    selected_view = st.sidebar.radio("Navigation", views, index=default_idx)

    st.sidebar.divider()
    st.sidebar.subheader("Scoped Overview Filters (View A Only)")
    st.sidebar.caption("Applies to dynamic summaries on View A only. Fixed full-period and holdout views ignore sidebar filters.")
    include_supp = st.sidebar.checkbox("Include Disaster Resources (Supplementary)", value=False)
    date_window = st.sidebar.selectbox(
        "Date Scope",
        ["Full Supplied Window (Sep 2025 – Sep 2026)", "Confirmed 2026 Only (Jan 1 – Sep 7, 2026)"],
        index=0,
    )
    exclude_flagged = st.sidebar.checkbox("Exclude Baseline-Flagged Traffic", value=True)
    device_opts = ["desktop", "mobile", "tablet", "smart tv"]
    selected_devices = st.sidebar.multiselect("Device Category", device_opts, default=device_opts)

    allowed_scopes = ["scoped", "supplementary"] if include_supp else ["scoped"]
    area_pool = sorted(
        data["detail"].loc[data["detail"]["scope_status"].isin(allowed_scopes), "content_area"].unique().tolist()
    )
    selected_areas = st.sidebar.multiselect("Content Areas", area_pool, default=area_pool)

    st.sidebar.divider()
    st.sidebar.caption(
        f"**Data Snapshot**: `2025-09-08` to `2026-09-08`  \n"
        f"**Model Version**: `v{model_bundle['model_version']}`  \n"
        f"**Raw SHA-256 Verified**: `{str(data['tlog']['hash_verified_unchanged'])}`"
    )

    filters = {
        "include_supp": include_supp,
        "date_window": date_window,
        "exclude_flagged": exclude_flagged,
        "devices": selected_devices,
        "areas": selected_areas,
        "allowed_scopes": allowed_scopes,
    }
    return selected_view, filters


def apply_filters(df: pd.DataFrame, filters: dict[str, Any]) -> pd.DataFrame:
    sub = df[df["scope_status"].isin(filters["allowed_scopes"])].copy()
    sub = sub[sub["sessions"].fillna(0) > 0]
    if filters["areas"]:
        sub = sub[sub["content_area"].isin(filters["areas"])]
    else:
        return sub.iloc[0:0]
    if filters["devices"]:
        sub = sub[sub["device_category"].isin(filters["devices"])]
    else:
        return sub.iloc[0:0]
    if filters["date_window"].startswith("Confirmed 2026"):
        sub = sub[sub["is_2026_confirmed"]]
    if filters["exclude_flagged"]:
        sub = sub[~sub["is_suspected_automated"].fillna(False)]
    return sub


def view_executive_overview(data: dict[str, Any], filters: dict[str, Any]) -> None:
    st.title("USDA.gov Digital Self-Service & Traffic Quality Overview")
    st.caption("**Scope:** Top KPIs and filtered chart below: **Uses sidebar filters.** Source-Reported Totals and Prioritized Roadmap remain fixed.")
    st.info(
        "**Analytical Scope Separation**: System-wide metrics come from GSA DAP snapshots (`analytics.usa.gov/agriculture`, "
        "participating USDA domains over rolling 30/90-day windows in late 2026). Scoped metrics come from the USDA.gov GA4 "
        "workbook (`2025-09-08` to `2026-09-08`, where confirmed 2026 dates span `Jan 1 – Sep 7, 2026`). "
        "Engagement reflects duration (>10s), multiple page/screen views, or at least one key event. It does not establish task completion."
    )

    filtered = apply_filters(data["detail"], filters)
    gt_scoped = data["grand_totals"][
        (data["grand_totals"]["scope_status"] == "scoped") & (data["grand_totals"]["device_category"] == "Totals")
    ]
    scr_b = data["scr_impact"]["baseline"]
    sr = data["metrics"]["screened"]["regression"]
    sc = data["metrics"]["screened"]["classification"]
    mae_pp = sr["tuned_random_forest"]["mae"] * 100.0

    col1, col2, col3, col4 = st.columns(4)
    if len(filtered) > 0:
        f_sess = float(filtered["sessions"].sum())
        f_eng = float(filtered["engaged_sessions"].sum())
        f_rate = safe_rate(f_eng, f_sess)
        col1.metric(
            "Summed Page-Associated Sessions",
            f"{int(round(f_sess)):,}",
            help="Uses sidebar filters. Summed across selected page-date-country-device cells; NOT deduplicated site visits.",
        )
        col2.metric(
            "Filtered Engagement Rate",
            fmt_pct(f_rate),
            help="Uses sidebar filters. Derived engaged_sessions / sessions for current filters.",
        )
    else:
        col1.metric("Summed Page-Associated Sessions", "0")
        col2.metric("Filtered Engagement Rate", "Unavailable")

    col3.metric(
        "DAP 30-Day USDA-Wide Sessions",
        "30.26M",
        delta="17.4% DAP Engagement (Fixed DAP)",
        help="Fixed GSA DAP rolling 30-day total ending Dec 5, 2026 across participating USDA properties. Sidebar filters do not apply.",
    )
    col4.metric(
        "Tuned RF Test Performance (Fixed)",
        f"MAE {sr['tuned_random_forest']['mae']:.3f} (~{mae_pp:.1f} pp)",
        delta=f"Modest lift | AUC {sc['tuned_random_forest']['roc_auc']:.3f} vs {sc['logistic_baseline']['roc_auc']:.3f} Logit",
        help=(
            f"Fixed holdout evaluation (~{mae_pp:.1f} percentage points average absolute error on engagement rate). "
            "Modest predictive improvement over baselines; Logistic baseline has higher Accuracy (0.659 vs 0.640). Sidebar filters do not apply."
        ),
    )
    st.caption(
        "**Note:** `Summed Page-Associated Sessions` reflects active detail cells for the selected sidebar filters and is **not** a deduplicated count of unique site visits. "
        "Model `MAE 0.319` equals approximately `31.9 percentage points` of average absolute error across `[0, 1]` engagement rates."
    )

    if len(filtered) == 0:
        st.warning("No records match the current filter combination. Adjust Device Category or Content Areas in the sidebar.")
        return

    st.subheader("Scoped Content Area Comparison (Filtered Detail View vs. Source-Reported Totals)")
    by_area = (
        filtered.groupby(["content_area", "scope_status"], as_index=False)
        .agg(sessions=("sessions", "sum"), engaged_sessions=("engaged_sessions", "sum"))
    )
    by_area["engagement_rate"] = by_area["engaged_sessions"] / by_area["sessions"]
    by_area["engagement_pct"] = by_area["engagement_rate"] * 100.0

    c1, c2 = st.columns([1.2, 1.0])
    with c1:
        st.caption("**Scope:** Uses sidebar filters. Page-associated detail sums are not deduplicated site visits.")
        fig = px.bar(
            by_area.sort_values("engagement_pct", ascending=True),
            x="engagement_pct",
            y="content_area",
            color="scope_status",
            orientation="h",
            text=by_area.sort_values("engagement_pct", ascending=True)["engagement_pct"].map(lambda x: f"{x:.1f}%"),
            color_discrete_map={"scoped": PURDUE_GOLD, "supplementary": TEAL},
            labels={"engagement_pct": "Engagement Rate (%)", "content_area": "Content Area", "scope_status": "Scope"},
            title="Engagement Rate by Content Area (Current Filter Selection)",
        )
        fig.update_layout(height=380, xaxis_range=[0, 95])
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        disp_gt = gt_scoped[["content_area", "sessions", "engaged_sessions", "derived_engagement_rate", "average_session_duration"]].copy()
        disp_gt["sessions"] = disp_gt["sessions"].map(lambda x: f"{int(x):,}")
        disp_gt["engaged_sessions"] = disp_gt["engaged_sessions"].map(lambda x: f"{int(x):,}")
        disp_gt["derived_engagement_rate"] = disp_gt["derived_engagement_rate"].map(lambda x: f"{x*100:.2f}%")
        disp_gt["average_session_duration"] = disp_gt["average_session_duration"].map(lambda x: f"{x:.1f}s")
        disp_gt.columns = ["Content Area", "Reported Sessions", "Reported Engaged", "Eng. Rate", "Avg Duration"]
        st.markdown("**Source-Reported Totals — Full Period, Unscreened**")
        st.caption("**Scope:** Fixed full-period analysis (`2025-09-08` to `2026-09-08`). Sidebar filters do not apply.")
        st.table(disp_gt.set_index("Content Area"))

    st.subheader("Top Recommended Priorities")
    st.caption("**Scope:** Fixed staged roadmap (`2025-09-08` to `2026-09-08` synthesis). Sidebar filters do not apply.")
    road = data["roadmap"][["priority_rank", "stage", "initiative", "target_pages", "evidence_strength"]].copy()
    st.dataframe(road, use_container_width=True, hide_index=True)


def view_usda_wide(data: dict[str, Any]) -> None:
    st.title("System-Wide USDA Overview (GSA Digital Analytics Program)")
    st.caption("**Scope:** Fixed GSA DAP rolling 30/90-day snapshots (ending Dec 5, 2026). Sidebar filters do not apply.")
    manifest = load_dap_manifest()
    cov = get_dap_coverage_status(manifest)

    st.info(f"**Coverage Boundary**: {cov.coverage_statement}")
    if not cov.has_snapshots:
        st.warning(cov.acquisition_note)
        return

    daily = load_dap_report_json("daily-sessions-30-days.json")
    devices_90 = load_dap_report_json("devices-90-days.json")
    top_dom = load_dap_report_json("top-domains-30-days.json")
    sources = load_dap_report_json("top-traffic-sources-30-days.json")
    countries_rt = load_dap_report_json("top-countries-realtime.json")
    eng_rate_30 = load_dap_report_json("engagement-rate-30-days.json")
    eng_dur_30 = load_dap_report_json("engagement-duration-30-days.json")

    c1, c2, c3 = st.columns(3)
    if eng_rate_30:
        er = float(eng_rate_30["data"][0]["engagementRate"])
        c1.metric("30-Day DAP Engagement Rate", f"{er*100:.2f}%", help="Window: Nov 6 – Dec 5, 2026 across DAP-participating USDA sites.")
    if eng_dur_30:
        dur_tot = float(eng_dur_30["data"][0]["userEngagementDuration"])
        sess_tot = float(eng_dur_30["data"][0]["visits"])
        c2.metric("30-Day Avg Engagement / Session", f"{dur_tot/sess_tot:.1f}s", delta=f"{int(sess_tot):,} sessions")
    if devices_90:
        c3.metric("90-Day DAP Active Users", f"{int(devices_90['totals']['activeUsers']):,}", help="90-day rolling active users ending Dec 5, 2026.")

    col_a, col_b = st.columns(2)
    with col_a:
        if daily:
            d_df = pd.DataFrame(daily["data"])
            d_df["visits"] = d_df["visits"].astype(float)
            fig = px.line(
                d_df,
                x="date",
                y="visits",
                markers=True,
                title=f"Daily Sessions — Participating USDA Sites (30-Day Window, taken {daily['taken_at'][:10]})",
                labels={"date": "Date (2026)", "visits": "Sessions"},
            )
            fig.update_traces(line_color=PURDUE_BLACK, marker_color=PURDUE_GOLD)
            st.plotly_chart(fig, use_container_width=True)
    with col_b:
        if top_dom:
            dom_df = pd.DataFrame(top_dom["data"]).head(12)
            dom_df["visits"] = dom_df["visits"].astype(float)
            dom_df["highlight"] = np.where(dom_df["domain"] == "usda.gov", "usda.gov (Core Domain)", "Other Participating USDA Domains")
            fig = px.bar(
                dom_df.sort_values("visits", ascending=True),
                x="visits",
                y="domain",
                color="highlight",
                orientation="h",
                color_discrete_map={"usda.gov (Core Domain)": PURDUE_GOLD, "Other Participating USDA Domains": SLATE},
                title="Top 12 Participating USDA Domains (Last 30 Days)",
                labels={"visits": "Sessions", "domain": "Hostname"},
            )
            st.plotly_chart(fig, use_container_width=True)

    col_c, col_d = st.columns(2)
    with col_c:
        if devices_90:
            by_dev = devices_90["totals"]["by_device"]
            dev_df = pd.DataFrame([{"device": k, "active_users": v} for k, v in by_dev.items()])
            fig = px.pie(
                dev_df,
                names="device",
                values="active_users",
                hole=0.45,
                color_discrete_sequence=[PURDUE_BLACK, PURDUE_GOLD, SLATE, TEAL],
                title=f"System-Wide USDA Device Mix (90-Day Active Users, taken {devices_90['taken_at'][:10]})",
            )
            st.plotly_chart(fig, use_container_width=True)
    with col_d:
        if sources:
            src_df = pd.DataFrame(sources["data"]).head(10)
            src_df["visits"] = src_df["visits"].astype(float)
            src_col = "session_source_medium" if "session_source_medium" in src_df.columns else "source"
            fig = px.bar(
                src_df.sort_values("visits", ascending=True),
                x="visits",
                y=src_col,
                orientation="h",
                title="Top 10 Traffic Sources (30-Day Participating USDA Sites)",
                labels={"visits": "Sessions", src_col: "Session Source / Medium"},
            )
            fig.update_traces(marker_color=TEAL)
            st.plotly_chart(fig, use_container_width=True)

    if countries_rt:
        st.subheader("Live Geographic Snapshot (`top-countries-realtime.json`)")
        c_df = pd.DataFrame(countries_rt["data"]).head(12)
        val_col = "activeUsers" if "activeUsers" in c_df.columns else "active_visitors"
        c_df[val_col] = c_df[val_col].astype(float)
        st.dataframe(c_df, use_container_width=True, hide_index=True)

    st.warning(
        "**Unavailable Historical Multi-Month 2026 Series**: Public static snapshots on `analytics.usa.gov/data/agriculture/` "
        "provide rolling 30-day and 90-day windows (plus note that legacy `today.json` and `devices.json` carry stale 2024–2025 "
        "timestamps, so we use `devices-90-days.json` and `daily-sessions-30-days.json` from Dec 2026). Full Jan–Dec 2026 "
        "historical trend series via `https://api.gsa.gov/analytics/dap/v2.0/agencies/agriculture/reports/<report>/data` "
        "require configuring a free `api.data.gov` key in `src/dap_loader.py`."
    )


def view_traffic_quality(data: dict[str, Any]) -> None:
    st.title("Traffic Quality Screening & Sensitivity Analysis")
    st.caption("**Scope:** Fixed full-period analysis (`2025-09-08` to `2026-09-08` active scoped detail cells). Sidebar filters do not apply; adjust the threshold preset below.")
    st.warning(
        "**Inference Boundary**: The GA4 workbook lacks IP addresses, HTTP user-agents, and server/CDN logs. "
        "Flagged cells are **suspected automated/anomalous aggregate groups**, NOT confirmed bots, and **unflagged traffic is not verified human traffic**. "
        "Isolation Forest (3% contamination setting—a modeling choice, not a measured bot rate) flags multivariate statistical anomalies rather than confirmed bots."
    )

    preset = st.selectbox(
        "Select Rule-Based Screening Threshold Preset",
        ["baseline", "conservative", "sensitive"],
        index=0,
        format_func=lambda x: {
            "conservative": "Conservative (>=5k sess, <4s, >=85% bounce, z>=6)",
            "baseline": "Baseline (>=1k sess, <5s, >=80% bounce, z>=4)",
            "sensitive": "Sensitive (>=250 sess, <8s, >=70% bounce, z>=3)",
        }[x],
    )
    scr = data["scr_impact"][preset]
    ov = scr["overall_active"]
    uf = scr["unflagged_active"]
    fl = scr["flagged_active"]
    if_fl = scr["if_flagged_active"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Raw Scoped Engagement", fmt_pct(ov["engagement_rate"]), delta=f"{ov['sessions']:,} sessions")
    c2.metric("Unflagged Scoped Engagement", fmt_pct(uf["engagement_rate"]), delta=f"{uf['sessions']:,} sessions")
    c3.metric("Rule-Flagged Group Sessions", f"{fl['sessions']:,}", delta=f"{fl['active_records']} aggregate cells")
    c4.metric(
        "Isolation Forest Outliers (3%)",
        f"{if_fl['sessions']:,}",
        delta=f"{if_fl['active_records']} cells (modeling choice)",
        help="Unsupervised statistical anomaly count using a 3% contamination modeling choice (not a measured bot rate or confirmed bot count).",
    )

    area_df = pd.DataFrame(scr["by_content_area"])
    area_df["raw_engagement_pct"] = area_df["raw_engagement_rate"] * 100.0
    area_df["screened_engagement_pct"] = area_df["screened_engagement_rate"] * 100.0

    col_l, col_r = st.columns(2)
    with col_l:
        melt = area_df.melt(
            id_vars=["content_area"],
            value_vars=["raw_engagement_pct", "screened_engagement_pct"],
            var_name="Regime",
            value_name="Engagement Rate (%)",
        )
        melt["Regime"] = melt["Regime"].replace(
            {"raw_engagement_pct": "Unfiltered Raw", "screened_engagement_pct": f"Screened ({preset})"}
        )
        fig = px.bar(
            melt,
            x="content_area",
            y="Engagement Rate (%)",
            color="Regime",
            barmode="group",
            color_discrete_map={"Unfiltered Raw": SLATE, f"Screened ({preset})": PURDUE_GOLD},
            title=f"Raw vs. Screened Engagement Rate by Page ({preset.title()} Preset)",
        )
        st.plotly_chart(fig, use_container_width=True)

    with col_r:
        active = data["detail"][
            (data["detail"]["scope_status"] == "scoped")
            & (data["detail"]["sessions"].fillna(0) >= 10)
            & (data["detail"]["if_anomaly_score"].notna())
        ]
        scores_all = active["if_anomaly_score"].to_numpy(dtype=float)
        bins = np.linspace(float(scores_all.min()), float(scores_all.max()), 41)
        centers = 0.5 * (bins[:-1] + bins[1:])
        flagged_mask = active["is_suspected_automated"].fillna(False).to_numpy(dtype=bool)
        c_unflagged, _ = np.histogram(scores_all[~flagged_mask], bins=bins)
        c_flagged, _ = np.histogram(scores_all[flagged_mask], bins=bins)
        hist_df = pd.DataFrame(
            {
                "Anomaly Score": np.concatenate([centers, centers]),
                "Aggregate Cells": np.concatenate([c_unflagged, c_flagged]),
                "Baseline Rule": ["Unflagged"] * len(centers) + ["Suspected Automated"] * len(centers),
            }
        )
        fig2 = px.bar(
            hist_df,
            x="Anomaly Score",
            y="Aggregate Cells",
            color="Baseline Rule",
            barmode="overlay",
            color_discrete_map={"Unflagged": SLATE, "Suspected Automated": "#B91C1C"},
            title="Isolation Forest Anomaly Score Distribution (Baseline Rule Overlay)",
        )
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Content-Area Impact & Reason Breakdown")
    st.dataframe(area_df, use_container_width=True, hide_index=True)

    flagged_sample = (
        data["detail"][data["detail"]["is_suspected_automated"].fillna(False)]
        .sort_values("sessions", ascending=False)[
            ["content_area", "iso_date", "country", "device_category", "sessions", "derived_engagement_rate", "average_session_duration", "rule_reasons"]
        ]
        .head(15)
    )
    st.markdown("**Top 15 Flagged Aggregate Cells (Baseline Preset)**")
    st.dataframe(flagged_sample, use_container_width=True, hide_index=True)


def view_predictive_drivers(data: dict[str, Any], model_bundle: dict[str, Any]) -> None:
    st.title("Predictive Modeling, Validation & Ranked Drivers")
    st.caption("**Scope:** Fixed holdout evaluation (`2026-06-27` to `2026-09-07`, trained on `2025-09-09`–`2026-06-26`). Sidebar filters do not apply.")
    m = data["metrics"]
    sp = m["split_info"]

    st.info(
        f"**Observational Unit & Target**: Models predict **aggregate group engagement rate** (`derived_engagement_rate` in `[0, 1]`) "
        f"and **high-engagement group indicator** (`rate >= {m['classification_threshold']:.3f}`, training median) for active scoped "
        f"`(page, date, country, device)` cells (`sessions >= 10`)—not individual application completion. "
        f"**Chronological Holdout**: Train `{sp['train_date_min']}`–`{sp['train_date_max']}` "
        f"(`{m['screened']['train_rows']:,}` screened rows); Untouched Test `{sp['test_date_min']}`–`{sp['test_date_max']}` (`{m['screened']['test_rows']:,}` screened rows). "
        "Only arrival-time ($t_0$) inputs are used—no duration, views, bounce, or event leakage."
    )

    sr = m["screened"]["regression"]
    sc = m["screened"]["classification"]
    ur = m["unfiltered"]["regression"]
    uc = m["unfiltered"]["classification"]

    st.subheader("1. Fixed Holdout Test Performance (Screened vs. Unfiltered)")
    rf_mae = sr["tuned_random_forest"]["mae"]
    st.caption(
        f"**Interpretation:** Tuned Random Forest shows **modest predictive improvement** over baselines (`MAE {rf_mae:.4f}`, "
        f"or approximately **{rf_mae*100:.1f} percentage points** of average absolute error across `[0, 1]` engagement rates). "
        f"In classification, Logistic Regression scores slightly higher on Accuracy (`{sc['logistic_baseline']['accuracy']:.4f}` vs "
        f"`{sc['tuned_random_forest']['accuracy']:.4f}`) and Balanced Accuracy (`{sc['logistic_baseline']['balanced_accuracy']:.4f}` vs "
        f"`{sc['tuned_random_forest']['balanced_accuracy']:.4f}`), whereas Tuned Random Forest achieves higher ROC-AUC "
        f"(`{sc['tuned_random_forest']['roc_auc']:.4f}` vs `{sc['logistic_baseline']['roc_auc']:.4f}`), PR-AUC (`{sc['tuned_random_forest']['pr_auc']:.4f}`), "
        f"and lower Brier score (`{sc['tuned_random_forest']['brier_score']:.4f}`)."
    )
    reg_df = pd.DataFrame(
        [
            {"Regime": "Screened", "Model": "Dummy Mean", **sr["dummy_mean"]},
            {"Regime": "Screened", "Model": "Ridge Baseline", **sr["ridge_baseline"]},
            {"Regime": "Screened", "Model": "Tuned Random Forest", **sr["tuned_random_forest"]},
            {"Regime": "Unfiltered", "Model": "Tuned Random Forest", **ur["tuned_random_forest"]},
        ]
    )[["Regime", "Model", "mae", "rmse", "r2", "weighted_mae", "weighted_r2"]]
    st.markdown("**Regression Task (Predicting Aggregate Engagement Rate)**")
    st.dataframe(reg_df.round(4), use_container_width=True, hide_index=True)

    cls_df = pd.DataFrame(
        [
            {"Regime": "Screened", "Model": "Dummy Majority", **sc["dummy_most_frequent"]},
            {"Regime": "Screened", "Model": "Logistic Baseline", **sc["logistic_baseline"]},
            {"Regime": "Screened", "Model": "Tuned Random Forest", **sc["tuned_random_forest"]},
            {"Regime": "Unfiltered", "Model": "Tuned Random Forest", **uc["tuned_random_forest"]},
        ]
    )[["Regime", "Model", "accuracy", "balanced_accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "brier_score"]]
    st.markdown("**Classification Task (High-Engagement Group Indicator; Accuracy != ROC-AUC)**")
    st.dataframe(cls_df.round(4), use_container_width=True, hide_index=True)

    col1, col2 = st.columns(2)
    with col1:
        drv = data["drivers"].sort_values("reg_mae_importance_mean", ascending=True)
        fig = go.Figure(
            go.Bar(
                x=drv["reg_mae_importance_mean"],
                y=drv["feature"],
                orientation="h",
                error_x=dict(type="data", array=drv["reg_mae_importance_std"]),
                marker_color=PURDUE_GOLD,
            )
        )
        fig.update_layout(
            title="Held-Out Permutation Importance (MAE Increase, 10 Repeats)",
            xaxis_title="MAE Increase When Permuted",
            yaxis_title="Arrival-Time Business Factor",
            height=380,
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        tp = data["test_preds"]
        sub_cmp = (
            tp.groupby(["content_area", "device_category"], as_index=False)
            .agg(
                test_cells=("sessions", "count"),
                obs_weighted=("target_engagement_rate", lambda s: float(np.average(s, weights=tp.loc[s.index, "sessions"]))),
                pred_weighted=("pred_engagement_rate_rf", lambda s: float(np.average(s, weights=tp.loc[s.index, "sessions"]))),
            )
        )
        fig2 = px.scatter(
            sub_cmp,
            x="obs_weighted",
            y="pred_weighted",
            color="content_area",
            symbol="device_category",
            size="test_cells",
            title="Untouched Test Split: Observed vs. RF Predicted (Weighted by Sessions)",
            labels={"obs_weighted": "Observed Engagement Rate", "pred_weighted": "RF Predicted Engagement Rate"},
        )
        fig2.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(dash="dash", color="gray"))
        fig2.update_layout(height=380)
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("2. Arrival-Time ($t_0$) Group Engagement Estimator (Saved Tuned RF)")
    st.caption("Estimates expected engagement rate for an aggregate cell matching supported training categories. Not an individual task-completion probability.")
    c_a, c_b, c_c, c_d = st.columns(4)
    in_area = c_a.selectbox("Content Area", model_bundle["supported_content_areas"])
    in_dev = c_b.selectbox("Device", model_bundle["supported_devices"])
    in_ctry = c_c.selectbox("Country Group", model_bundle["top_countries"] + ["Other"])
    in_dow = c_d.selectbox("Day of Week", ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])

    # Check if (area, dev) combination has sufficient support in training
    train_check = data["detail"][
        (data["detail"]["scope_status"] == "scoped")
        & (data["detail"]["content_area"] == in_area)
        & (data["detail"]["device_category"] == in_dev)
        & (data["detail"]["sessions"].fillna(0) >= 10)
    ]
    if len(train_check) < 5:
        st.warning(
            f"Unsupported or sparse combination (`{in_area}` + `{in_dev}` has only {len(train_check)} active cells). "
            "Prediction suppressed to avoid unreliable extrapolation."
        )
    else:
        row_df = pd.DataFrame(
            [
                {
                    "content_area": in_area,
                    "device_category": in_dev,
                    "country_grouped": in_ctry,
                    "day_of_week": in_dow,
                    "is_us": 1 if in_ctry == "United States" else 0,
                    "is_weekend": 1 if in_dow in {"Saturday", "Sunday"} else 0,
                }
            ]
        )[ALL_MODEL_INPUT_COLS]
        p_rate = float(np.clip(model_bundle["rf_regressor"].predict(row_df)[0], 0.0, 1.0))
        p_prob = float(model_bundle["rf_classifier"].predict_proba(row_df)[0, 1])
        m1, m2 = st.columns(2)
        m1.metric("RF Predicted Group Engagement Rate", f"{p_rate*100:.1f}%")
        m2.metric(
            f"P(Group Rate >= {model_bundle['classification_threshold']*100:.1f}%)",
            f"{p_prob*100:.1f}%",
            help="Probability that an aggregate group cell exceeds the training median engagement rate; NOT individual conversion.",
        )


def view_profiles(data: dict[str, Any]) -> None:
    st.title("Observable Access-Context Profiles & Testable Service Actions")
    st.caption(
        "**Scope:** Fixed full-period (`2025-09-08` to `2026-09-08` active scoped cells) and fixed holdout (`2026-06-27` to `2026-09-07`). "
        "Sidebar filters do not apply. Profiles describe aggregate arrival conditions—not demographics or intent—and separate "
        "data support for observed patterns from unverified barrier hypotheses and untested interventions."
    )
    prof = data["profiles"]
    for _, row in prof.iterrows():
        with st.expander(f"{row['profile_id']}: {row['profile_name']} — {row['evidence_strength']}", expanded=(row["profile_id"] in {"P1", "P2"})):
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Full-Period Sessions", f"{int(row['full_period_sessions']):,}")
            c2.metric("Test Observed Eng. Rate", fmt_pct(row["test_observed_weighted_eng_rate"]))
            c3.metric("Test RF Predicted Rate", fmt_pct(row["test_rf_pred_weighted_rate"]))
            c4.metric("Test P(High-Eng. Group)", fmt_pct(row["test_rf_pred_high_eng_group_prob"]))
            st.markdown(f"- **Observable Rule**: `{row['observable_rule']}`")
            st.markdown(f"- **Data Support vs. Hypothesis / Intervention Status**: {row['evidence_strength']}")
            st.markdown(f"- **Focus Content Areas**: {row['focus_areas']}")
            st.markdown(f"- **Observed Pattern & Hypothesis**: {row['barrier_hypothesis']}")
            st.markdown(f"- **Proposed Action / Pilot**: {row['recommended_action']}")
            st.markdown(f"- **Official Resource Links**: {row['official_links']}")
            st.markdown(f"- **Validation Measure**: {row['pilot_kpi']} (*{row['validation_needed']}*)")


def view_friction_map(data: dict[str, Any]) -> None:
    st.title("Content Friction Map & Testable Action Roadmap")
    st.caption(
        "**Scope:** Fixed full-period active-cell summary (`2025-09-08` to `2026-09-08`, minimum 10 active cells per Profile × Page cell; "
        "Disaster Resources shown as supplementary) and fixed staged roadmap. Sidebar filters do not apply. Large session counts reflect data support, not proven friction causes."
    )
    fric = data["friction"]

    piv = fric.pivot(index="profile_name", columns="content_area", values="engagement_rate") * 100.0
    col_order = ["Grants and Loans", "Veterans", "Homepage", "Press Releases", "Product of USA", "Radio", "Disaster Resources"]
    piv = piv[[c for c in col_order if c in piv.columns]]
    fig = px.imshow(
        piv,
        text_auto=".1f",
        color_continuous_scale="YlOrBr",
        labels=dict(x="Content Area (Disaster Resources = Supplementary)", y="Access-Context Profile", color="Eng. Rate (%)"),
        title="Observed Engagement Rate (%) Matrix — Hover or Select Below for Data Support & Hypothesis",
    )
    fig.update_layout(height=420)
    st.plotly_chart(fig, use_container_width=True)

    c1, c2 = st.columns(2)
    sel_prof = c1.selectbox("Inspect Profile", fric["profile_name"].unique().tolist())
    sel_area = c2.selectbox("Inspect Content Area", fric["content_area"].unique().tolist())
    cell = fric[(fric["profile_name"] == sel_prof) & (fric["content_area"] == sel_area)].iloc[0]

    st.markdown(f"### {cell['profile_id']} × {cell['content_area']} (`{cell['scope_status']}` | Support: **{cell['support_status']}**)")
    st.markdown(f"- **Observed Pattern (Data Support)**: {cell['observed_evidence']}")
    st.markdown(f"- **Possible Explanation (Untested Hypothesis)**: {cell['friction_hypothesis']}")
    st.markdown(f"- **Proposed Investigation / Test / Pilot**: {cell['proposed_action']}")

    st.subheader("Staged Prioritized Roadmap")
    st.dataframe(data["roadmap"], use_container_width=True, hide_index=True)


def view_chatbot(data: dict[str, Any], filters: dict[str, Any]) -> None:
    st.title("Strategic AI Analytics Assistant")
    st.caption(
        "**Scope:** Sidebar filters are passed only as display context (`[UI-CONTEXT]`); all quantitative metrics come from fixed precomputed evidence packs (`EV-*`)."
    )
    llm_cfg = get_llm_config()
    if llm_cfg.is_configured:
        provider_label = "Gemini configured" if llm_cfg.provider == "gemini" else f"Provider configured (`{llm_cfg.provider}`)"
        st.info(
            f"**{provider_label}** (`{llm_cfg.model}`). Waiting for your question—no request has been sent yet. "
            "Answers stay grounded in precomputed project evidence."
        )
    else:
        st.warning(
            "**No Provider Key Configured**: Running in **Offline Evidence Browser Fallback** mode (not a live AI response). "
            "To enable live LLM answers, configure `OPENAI_API_KEY`, `GEMINI_API_KEY`, or `ANTHROPIC_API_KEY` in `.streamlit/secrets.toml`."
        )

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "last_chat_status" not in st.session_state:
        st.session_state.last_chat_status = None

    st.markdown("**Suggested Executive Questions:**")
    btn_cols = st.columns(3)
    picked_q = None
    for idx, q in enumerate(SUGGESTED_QUESTIONS):
        if btn_cols[idx % 3].button(q, key=f"sq_{idx}", use_container_width=True):
            picked_q = q

    user_q = st.chat_input("Ask a question grounded in the USDA.gov project findings...")
    active_q = picked_q or user_q

    if st.button("Clear Chat History"):
        st.session_state.chat_history = []
        st.session_state.last_chat_status = None

    if active_q:
        ui_ctx = {
            "date_window": filters["date_window"],
            "exclude_flagged": filters["exclude_flagged"],
            "selected_areas": filters["areas"],
            "selected_devices": filters["devices"],
        }
        res = ask_strategic_assistant(active_q, st.session_state.chat_history, ui_context=ui_ctx)
        ans = res["answer"]
        st.session_state.last_chat_status = {
            "mode": res["mode"],
            "provider": res.get("provider"),
            "model": res.get("model"),
            "error": res.get("error"),
        }
        if res.get("error"):
            ans = f"> *{res['error']}*\n\n{ans}"
        st.session_state.chat_history.append({"role": "user", "content": active_q})
        st.session_state.chat_history.append({"role": "assistant", "content": ans})
        st.session_state.chat_history = st.session_state.chat_history[-16:]

    status = st.session_state.last_chat_status
    if status:
        if status["mode"] == "live_llm":
            st.success(f"Successful AI response received from `{status['provider']}` (`{status['model']}`).")
        elif status["mode"] in {"api_error_fallback", "provider_error"}:
            st.error(f"Provider request failed ({status.get('error')}). Showing deterministic evidence fallback.")
        elif status["mode"] == "offline_evidence_fallback":
            st.warning("No provider key configured. Last reply used Offline Evidence Browser Fallback.")

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])


def view_methods_and_sources(data: dict[str, Any]) -> None:
    st.title("Methods, Data Dictionary, Model Card & Sources")
    st.caption("**Scope:** Fixed methodology documentation, data dictionary, Model Card, references, and CSV downloads. Sidebar filters do not apply.")
    tab1, tab2, tab3, tab4 = st.tabs(["Data Dictionary & Audit", "Model Card", "APA 7 References", "Downloads"])

    with tab1:
        st.dataframe(data["data_dictionary"], use_container_width=True, hide_index=True)
        audit_md = resolve_path("outputs/data_audit.md")
        if audit_md.exists():
            st.markdown(audit_md.read_text(encoding="utf-8"))

    with tab2:
        mc = resolve_path("docs/model_card.md")
        if mc.exists():
            st.markdown(mc.read_text(encoding="utf-8"))

    with tab3:
        refs = resolve_path("research/references.md")
        if refs.exists():
            st.markdown(refs.read_text(encoding="utf-8"))

    with tab4:
        st.download_button(
            "Download Grand Totals Summary (CSV)",
            data["grand_totals"].to_csv(index=False).encode("utf-8"),
            file_name="usda_grand_totals.csv",
            mime="text/csv",
        )
        st.download_button(
            "Download Driver Rankings (CSV)",
            data["drivers"].to_csv(index=False).encode("utf-8"),
            file_name="usda_driver_rankings.csv",
            mime="text/csv",
        )
        st.download_button(
            "Download Profile Summary (CSV)",
            data["profiles"].to_csv(index=False).encode("utf-8"),
            file_name="usda_profile_summary.csv",
            mime="text/csv",
        )
        st.download_button(
            "Download Content Friction Map (CSV)",
            data["friction"].to_csv(index=False).encode("utf-8"),
            file_name="usda_content_friction_map.csv",
            mime="text/csv",
        )


def main() -> None:
    data = load_app_data()
    model_bundle = load_trusted_models()
    view, filters = render_sidebar(data, model_bundle)

    if view.startswith("A."):
        view_executive_overview(data, filters)
    elif view.startswith("B."):
        view_usda_wide(data)
    elif view.startswith("C."):
        view_traffic_quality(data)
    elif view.startswith("D."):
        view_predictive_drivers(data, model_bundle)
    elif view.startswith("E."):
        view_profiles(data)
    elif view.startswith("F."):
        view_friction_map(data)
    elif view.startswith("G."):
        view_chatbot(data, filters)
    else:
        view_methods_and_sources(data)


if __name__ == "__main__":
    main()
