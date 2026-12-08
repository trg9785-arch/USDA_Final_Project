"""Transparent rule-based and Isolation Forest traffic-quality screening.

Important methodological rules:
- Never uses country alone or short duration alone to label traffic as automated.
- Never overwrites raw data; stores flags, scores, reasons, and rule versions separately.
- Distinguishes suspected automated/anomalous traffic from confirmed bots (which require
  server/CDN/user-agent evidence unavailable in this GA4 workbook).
- Supports fitting Isolation Forest and group reference statistics strictly on a
  training split and freezing parameters before scoring held-out evaluation rows.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler

SCREENING_VERSION = "2.0.0"

IF_FEATURES = [
    "log_sessions",
    "log_duration",
    "views_per_session",
    "derived_bounce_rate",
    "events_per_session",
    "volume_robust_z",
]

SENSITIVITY_PRESETS: dict[str, dict[str, float]] = {
    "conservative": {
        "min_sessions": 5000.0,
        "short_duration_s": 4.0,
        "high_bounce": 0.85,
        "robust_z_spike": 6.0,
        "max_views_per_session": 1.03,
    },
    "baseline": {
        "min_sessions": 1000.0,
        "short_duration_s": 5.0,
        "high_bounce": 0.80,
        "robust_z_spike": 4.0,
        "max_views_per_session": 1.05,
    },
    "sensitive": {
        "min_sessions": 250.0,
        "short_duration_s": 8.0,
        "high_bounce": 0.70,
        "robust_z_spike": 3.0,
        "max_views_per_session": 1.10,
    },
}


@dataclass
class FrozenScreeningArtifacts:
    """Statistics and Isolation Forest model fitted strictly on training data."""

    group_medians: dict[tuple[str, str], float]
    group_mads: dict[tuple[str, str], float]
    country_peak_shares: dict[tuple[str, str], float]
    scaler: RobustScaler | None
    iso_forest: IsolationForest | None
    contamination: float
    random_state: int


def compute_engineered_screening_signals(
    df: pd.DataFrame,
    fit_stats: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute aggregate anomaly signals; if fit_stats is None, estimate reference medians/MADs from df."""
    out = pd.DataFrame(index=df.index)
    sess = df["sessions"].astype(float)
    dur = df["average_session_duration"].astype(float)
    vps = df["views_per_session"].astype(float)
    bounce = df["derived_bounce_rate"].astype(float)
    ev = df["event_count"].astype(float)

    out["log_sessions"] = np.where(sess > 0, np.log1p(sess), np.nan)
    out["log_duration"] = np.where(dur >= 0, np.log1p(dur), np.nan)
    out["views_per_session"] = vps
    out["derived_bounce_rate"] = bounce
    out["events_per_session"] = np.where(sess > 0, ev / sess, np.nan)

    if fit_stats is None:
        medians: dict[tuple[str, str], float] = {}
        mads: dict[tuple[str, str], float] = {}
        active = df[sess > 0]
        for (area, dev), grp in active.groupby(["content_area", "device_category"]):
            vals = np.log1p(grp["sessions"].dropna().astype(float))
            med = float(np.median(vals)) if len(vals) else 0.0
            mad = float(np.median(np.abs(vals - med))) if len(vals) else 1.0
            medians[(str(area), str(dev))] = med
            mads[(str(area), str(dev))] = max(mad, 0.25)

        # Country peak-day share within content area (measures extreme temporal burst)
        peak_shares: dict[tuple[str, str], float] = {}
        area_country_tot = active.groupby(["content_area", "country"])["sessions"].sum()
        area_country_date = active.groupby(["content_area", "country", "month", "day"])["sessions"].sum()
        for (area, ctry), tot_s in area_country_tot.items():
            if tot_s > 0:
                max_day_s = area_country_date.loc[(area, ctry)].max()
                peak_shares[(str(area), str(ctry))] = float(max_day_s / tot_s)
            else:
                peak_shares[(str(area), str(ctry))] = 0.0

        fit_stats = {
            "group_medians": medians,
            "group_mads": mads,
            "country_peak_shares": peak_shares,
        }

    med_series = [
        fit_stats["group_medians"].get((str(a), str(d)), 0.0)
        for a, d in zip(df["content_area"], df["device_category"])
    ]
    mad_series = [
        fit_stats["group_mads"].get((str(a), str(d)), 1.0)
        for a, d in zip(df["content_area"], df["device_category"])
    ]
    z_vals = (out["log_sessions"] - np.array(med_series)) / (1.4826 * np.array(mad_series))
    out["volume_robust_z"] = np.where(sess > 0, z_vals, np.nan)
    out["country_peak_day_share"] = [
        fit_stats["country_peak_shares"].get((str(a), str(c)), 0.0)
        for a, c in zip(df["content_area"], df["country"])
    ]
    return out, fit_stats


def apply_rule_screening(
    df: pd.DataFrame,
    signals: pd.DataFrame,
    preset: str = "baseline",
) -> pd.DataFrame:
    """Apply transparent multi-signal rules (no country-only or duration-only rules)."""
    p = SENSITIVITY_PRESETS[preset]
    sess = df["sessions"].fillna(0.0).astype(float)
    dur = df["average_session_duration"].astype(float)
    vps = signals["views_per_session"].astype(float)
    bounce = signals["derived_bounce_rate"].astype(float)
    rz = signals["volume_robust_z"].astype(float)
    peak_share = signals["country_peak_day_share"].astype(float)

    active_enough = sess >= p["min_sessions"]
    ultra_short = dur.notna() & (dur < p["short_duration_s"])
    shallow_views = vps.notna() & (vps <= p["max_views_per_session"])
    high_bounce = bounce.notna() & (bounce >= p["high_bounce"])
    extreme_volume = rz.notna() & (rz >= p["robust_z_spike"])
    temporal_burst = peak_share >= 0.15

    # Rule 1: High-volume ultra-short shallow bursts (requires >=3 corroborating signals)
    rule_burst = active_enough & ultra_short & shallow_views & (extreme_volume | high_bounce | temporal_burst)
    # Rule 2: Extreme volume spike + shallow low-engagement (e.g., high bounce & rapid/shallow)
    rule_spike = (sess >= max(p["min_sessions"], 5000.0)) & extreme_volume & high_bounce & shallow_views

    flagged = rule_burst | rule_spike

    labels: list[str] = []
    reasons: list[str] = []
    for idx in range(len(df)):
        s_val = float(sess.iloc[idx])
        if s_val <= 0 or pd.isna(df["derived_engagement_rate"].iloc[idx]):
            labels.append("insufficient_evidence")
            reasons.append("zero_or_missing_sessions")
            continue
        if s_val < 10.0:
            labels.append("insufficient_evidence")
            reasons.append("low_cell_volume_lt10")
            continue
        r_list: list[str] = []
        if bool(rule_burst.iloc[idx]):
            r_list.append("R1_high_vol_ultrashort_shallow_burst")
        if bool(rule_spike.iloc[idx]):
            r_list.append("R2_extreme_volume_spike_high_bounce")
        if r_list:
            labels.append("suspected_automated")
            reasons.append(";".join(r_list))
        else:
            labels.append("unflagged")
            reasons.append("none")

    return pd.DataFrame(
        {
            "record_id": df["record_id"].values,
            "rule_preset": preset,
            "screening_label": labels,
            "is_suspected_automated": flagged.values,
            "rule_reasons": reasons,
            "volume_robust_z": rz.values,
            "country_peak_day_share": peak_share.values,
        },
        index=df.index,
    )


def fit_isolation_forest_screening(
    train_df: pd.DataFrame,
    contamination: float = 0.03,
    random_state: int = 42,
) -> FrozenScreeningArtifacts:
    """Fit group stats, scaler, and Isolation Forest strictly on training records."""
    signals, fit_stats = compute_engineered_screening_signals(train_df, fit_stats=None)
    active_mask = (train_df["sessions"].fillna(0) >= 10) & signals[IF_FEATURES].notna().all(axis=1)
    X_train = signals.loc[active_mask, IF_FEATURES].to_numpy(dtype=float)

    if len(X_train) < 50:
        return FrozenScreeningArtifacts(
            group_medians=fit_stats["group_medians"],
            group_mads=fit_stats["group_mads"],
            country_peak_shares=fit_stats["country_peak_shares"],
            scaler=None,
            iso_forest=None,
            contamination=contamination,
            random_state=random_state,
        )

    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(X_train)
    iso = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=random_state,
        n_jobs=1,
    )
    iso.fit(X_scaled)
    return FrozenScreeningArtifacts(
        group_medians=fit_stats["group_medians"],
        group_mads=fit_stats["group_mads"],
        country_peak_shares=fit_stats["country_peak_shares"],
        scaler=scaler,
        iso_forest=iso,
        contamination=contamination,
        random_state=random_state,
    )


def score_with_frozen_screening(
    df: pd.DataFrame,
    artifacts: FrozenScreeningArtifacts,
    preset: str = "baseline",
) -> pd.DataFrame:
    """Score any split (train or held-out test) using frozen training screening artifacts."""
    fit_stats = {
        "group_medians": artifacts.group_medians,
        "group_mads": artifacts.group_mads,
        "country_peak_shares": artifacts.country_peak_shares,
    }
    signals, _ = compute_engineered_screening_signals(df, fit_stats=fit_stats)
    rule_df = apply_rule_screening(df, signals, preset=preset)

    if_score = np.full(len(df), np.nan, dtype=float)
    if_flag = np.zeros(len(df), dtype=bool)
    if artifacts.scaler is not None and artifacts.iso_forest is not None:
        valid_mask = (df["sessions"].fillna(0) >= 10) & signals[IF_FEATURES].notna().all(axis=1)
        if valid_mask.any():
            X_scaled = artifacts.scaler.transform(signals.loc[valid_mask, IF_FEATURES].to_numpy(dtype=float))
            # decision_function: higher = more normal; invert so higher = more anomalous
            if_score[valid_mask.to_numpy()] = -artifacts.iso_forest.decision_function(X_scaled)
            if_flag[valid_mask.to_numpy()] = artifacts.iso_forest.predict(X_scaled) == -1

    rule_df["if_anomaly_score"] = if_score
    rule_df["is_if_anomaly"] = if_flag
    rule_df["screening_version"] = SCREENING_VERSION
    return rule_df


def summarize_screening_impact(df: pd.DataFrame, screen_df: pd.DataFrame) -> dict[str, Any]:
    """Compute compatible before/after engagement comparisons and content-area breakdown."""
    merged = df.join(screen_df.drop(columns=["record_id"]))
    active = merged[merged["sessions"].fillna(0) > 0].copy()

    def _agg(sub: pd.DataFrame) -> dict[str, Any]:
        s = float(sub["sessions"].sum())
        e = float(sub["engaged_sessions"].sum())
        return {
            "active_records": int(len(sub)),
            "sessions": int(round(s)),
            "engaged_sessions": int(round(e)),
            "engagement_rate": float(e / s) if s > 0 else None,
            "bounce_rate": float(1.0 - (e / s)) if s > 0 else None,
        }

    unflagged = active[~active["is_suspected_automated"]]
    flagged = active[active["is_suspected_automated"]]

    by_area: list[dict[str, Any]] = []
    for area, grp in active.groupby("content_area"):
        raw_s = float(grp["sessions"].sum())
        raw_e = float(grp["engaged_sessions"].sum())
        flg = grp[grp["is_suspected_automated"]]
        unf = grp[~grp["is_suspected_automated"]]
        unf_s = float(unf["sessions"].sum())
        unf_e = float(unf["engaged_sessions"].sum())
        by_area.append(
            {
                "content_area": area,
                "scope_status": str(grp["scope_status"].iloc[0]),
                "raw_records": int(len(grp)),
                "flagged_records": int(len(flg)),
                "raw_sessions": int(round(raw_s)),
                "flagged_sessions": int(round(flg["sessions"].sum())),
                "flagged_session_share": float(flg["sessions"].sum() / raw_s) if raw_s > 0 else 0.0,
                "raw_engagement_rate": float(raw_e / raw_s) if raw_s > 0 else None,
                "screened_engagement_rate": float(unf_e / unf_s) if unf_s > 0 else None,
                "engagement_delta_pp": (
                    float((unf_e / unf_s - raw_e / raw_s) * 100.0)
                    if (raw_s > 0 and unf_s > 0)
                    else None
                ),
            }
        )

    return {
        "overall_active": _agg(active),
        "unflagged_active": _agg(unflagged),
        "flagged_active": _agg(flagged),
        "if_flagged_active": _agg(active[active["is_if_anomaly"]]),
        "by_content_area": by_area,
    }
