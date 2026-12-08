"""Evidence-based access-context visitor profiles, content friction map, and staged AI roadmap.

Profiles are defined strictly on observable arrival-time (t0) access dimensions
(geography, device category, traffic-quality status) without fabricating demographics,
occupations, veteran status, or individual intent. Metrics are computed out-of-sample
on the untouched test split and verified for minimum support.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

OFFICIAL_USDA_LINKS = {
    "Homepage": "https://www.usda.gov/",
    "Press Releases": "https://www.usda.gov/media/press-releases",
    "Radio": "https://www.usda.gov/media/radio",
    "Product of USA": "https://www.usda.gov/usa",
    "Grants and Loans": "https://www.usda.gov/topics/grants-and-loans",
    "Veterans": "https://www.usda.gov/topics/veterans",
    "Disaster Resources": "https://www.usda.gov/topics/disaster",
}

PROFILE_DEFINITIONS = [
    {
        "profile_id": "P1",
        "profile_name": "US Mobile Visitors",
        "observable_rule": "country == 'United States' AND device_category == 'mobile' AND unflagged",
        "focus_areas": "Grants and Loans, Veterans, Homepage, Press Releases (plus Disaster Resources)",
        "barrier_hypothesis": (
            "Observed pattern: High mobile share on citizen-service portals (60%+ Grants, 73%+ Veterans) with lower mobile "
            "than desktop engagement rate (9–13 pp gap in Row-9 totals). Possible explanation (untested hypothesis): "
            "Dense federal text and multi-link layouts on small screens may contribute to early exits before handoff, "
            "or visitors may complete quick lookups without triggering a key event. Large sample volume does not establish the cause."
        ),
        "recommended_action": (
            "Test mobile-first sticky action checklists, collapsible plain-language summaries, "
            "and direct one-tap links to farmers.gov / grants.gov in a small usability pilot."
        ),
        "official_links": "https://www.usda.gov/topics/grants-and-loans | https://www.usda.gov/topics/veterans",
        "pilot_kpi": "Measured outbound application-portal CTR & mobile checklist completion in pilot testing (intervention effectiveness unmeasured).",
        "validation_needed": "Instrument GA4 outbound_click & file_download key events; test in a 5-user mobile usability study.",
    },
    {
        "profile_id": "P2",
        "profile_name": "US Desktop Visitors",
        "observable_rule": "country == 'United States' AND device_category == 'desktop' AND unflagged",
        "focus_areas": "Homepage, Press Releases, Product of USA, Grants and Loans",
        "barrier_hypothesis": (
            "Observed pattern: Desktop Press Releases log higher views/session alongside lower Row-9 engagement rate than mobile, "
            "and unflagged US Desktop Radio shows 27.4% engagement. Possible explanation (untested hypothesis): "
            "Search/filter friction locating older releases or untracked HTML5 audio plays and quick lookups. "
            "Lower engagement does not establish task failure."
        ),
        "recommended_action": (
            "Investigate search query logs and pilot faceted topic/date filters on Press Releases, "
            "comparison tables on Grants & Loans, and HTML5 audio_start/progress key-event tracking on Radio."
        ),
        "official_links": "https://www.usda.gov/media/press-releases | https://www.usda.gov/media/radio",
        "pilot_kpi": "Measured site-search refinement rate & audio_start / download key-event coverage (unmeasured prior to pilot).",
        "validation_needed": "Inspect internal search query logs and test media/download key-event instrumentation.",
    },
    {
        "profile_id": "P3",
        "profile_name": "US Tablet Visitors",
        "observable_rule": "country == 'United States' AND device_category == 'tablet' AND unflagged",
        "focus_areas": "Homepage, Grants and Loans, Press Releases",
        "barrier_hypothesis": (
            "Observed pattern: Small overall session volume with 69.1% holdout observed weighted engagement "
            "(note lower 61.7% observed rate on Grants and Loans). Possible explanation (untested hypothesis): "
            "Responsive breakpoints (768px–1024px) may hide navigation elements or table columns differently from desktop."
        ),
        "recommended_action": (
            "Investigate USWDS responsive tablet breakpoint rendering during routine QA; defer custom UX investment unless issues are reproduced."
        ),
        "official_links": "https://www.usda.gov/",
        "pilot_kpi": "Measured tablet layout accessibility checks and bounce comparison vs. desktop (no redesign outcome assumed).",
        "validation_needed": "Cross-viewport QA inspection (768px–1024px) before scoped redesign.",
    },
    {
        "profile_id": "P4",
        "profile_name": "International Unflagged Visitors",
        "observable_rule": "country != 'United States' AND unflagged",
        "focus_areas": "Homepage, Press Releases, Product of USA, Radio (unflagged)",
        "barrier_hypothesis": (
            "Observed pattern: 5.15M full-period sessions in unflagged non-US groups with lower average engagement (29.5% full period; 47.6% holdout) "
            "and 4.78 views/session on Press Releases. Possible explanation (untested hypothesis): Unflagged traffic mixes legitimate international "
            "trade/research readers with unflagged quick-lookup or residual non-human traffic (unflagged traffic is not verified human traffic)."
        ),
        "recommended_action": (
            "Test concise scope callouts (domestic vs. export labeling on Product of USA) and multilingual key-page summaries; "
            "do NOT assume unflagged international traffic is human or block non-US visitors as bots."
        ),
        "official_links": "https://www.usda.gov/usa | https://www.usda.gov/media/press-releases",
        "pilot_kpi": "Measured guidance download key events and scope-callout engagement among international slices (unmeasured pre-pilot).",
        "validation_needed": "Correlate international traffic segments with referral metadata and CDN/server logs when available.",
    },
    {
        "profile_id": "P5",
        "profile_name": "Suspected Automated / Anomalous Traffic",
        "observable_rule": "is_suspected_automated == True (multi-signal volume/duration/shallow/bounce burst)",
        "focus_areas": "Radio (primary), Press Releases (minor)",
        "barrier_hypothesis": (
            "Observed pattern: 115 multi-signal burst cells (4.28M sessions, mostly Radio averaging <5s with <=1.05 views/session, "
            "spanning overseas and 22 US burst cells). Possible explanation (untested hypothesis): Automated polling, scraping, or RSS/audio checks; "
            "not verified as bots without server/CDN logs."
        ),
        "recommended_action": (
            "Investigate flagged date-country windows against CDN/WAF user-agent and IP logs while keeping flagged cells separated in executive KPI reporting."
        ),
        "official_links": "https://www.usda.gov/media/radio",
        "pilot_kpi": "Share of flagged burst windows explained in CDN/WAF telemetry & clearer separation of raw vs. screened metrics.",
        "validation_needed": "Cross-check flagged windows in server/CDN request logs (GA4 export alone cannot confirm bots).",
    },
]


def assign_access_profile(df: pd.DataFrame) -> pd.Series:
    """Assign mutually exclusive arrival-time access-context profile ID (P1-P5)."""
    is_auto = df["is_suspected_automated"].fillna(False).astype(bool)
    is_us = df["country"] == "United States"
    dev = df["device_category"].astype(str).str.lower()

    conditions = [
        is_auto,
        is_us & (dev == "mobile"),
        is_us & (dev == "desktop"),
        is_us & (dev == "tablet"),
        ~is_us,
    ]
    choices = ["P5", "P1", "P2", "P3", "P4"]
    return pd.Series(np.select(conditions, choices, default="P4"), index=df.index)


def _wilson_ci(successes: float, n: float, z: float = 1.96) -> tuple[float | None, float | None]:
    """Effective aggregate Wilson interval using record count or capped support note."""
    if n <= 0:
        return None, None
    p = np.clip(successes / n, 0.0, 1.0)
    denom = 1.0 + z**2 / n
    center = (p + z**2 / (2.0 * n)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + z**2 / (4.0 * n)) / n)) / denom
    return float(max(0.0, center - half)), float(min(1.0, center + half))


def build_profile_summary(
    df_all_active: pd.DataFrame,
    test_pred_df: pd.DataFrame,
    min_support_records: int = 20,
) -> pd.DataFrame:
    """Compute observed, out-of-sample predicted, and support metrics for P1-P5."""
    all_df = df_all_active.copy()
    all_df["profile_id"] = assign_access_profile(all_df)

    test_df = test_pred_df.copy()
    test_df["profile_id"] = assign_access_profile(test_df)

    rows: list[dict[str, Any]] = []
    for pdef in PROFILE_DEFINITIONS:
        pid = pdef["profile_id"]
        sub_all = all_df[(all_df["profile_id"] == pid) & (all_df["scope_status"] == "scoped")]
        sub_test = test_df[test_df["profile_id"] == pid]

        all_recs = int(len(sub_all))
        all_sess = int(round(sub_all["sessions"].sum())) if all_recs else 0
        all_eng = int(round(sub_all["engaged_sessions"].sum())) if all_recs else 0
        obs_all_rate = float(all_eng / all_sess) if all_sess > 0 else None

        test_recs = int(len(sub_test))
        test_sess = int(round(sub_test["sessions"].sum())) if test_recs else 0
        test_eng = int(round(sub_test["engaged_sessions"].sum())) if test_recs else 0
        obs_test_rate = float(test_eng / test_sess) if test_sess > 0 else None

        # Out-of-sample RF predictions (mean across cells and session-weighted)
        if test_recs > 0:
            pred_rate_unw = float(sub_test["pred_engagement_rate_rf"].mean())
            pred_rate_w = float(
                np.average(sub_test["pred_engagement_rate_rf"], weights=sub_test["sessions"])
            )
            pred_prob_high = float(sub_test["pred_prob_high_eng_rf"].mean())
            obs_test_unw = float(sub_test["target_engagement_rate"].mean())
            ci_lo = float(np.percentile(sub_test["target_engagement_rate"], 25))
            ci_hi = float(np.percentile(sub_test["target_engagement_rate"], 75))
        else:
            pred_rate_unw = None
            pred_rate_w = None
            pred_prob_high = None
            obs_test_unw = None
            ci_lo, ci_hi = None, None

        if pid == "P5":
            ev_strength = (
                "High data support for burst pattern (115 multi-signal cells); explanation unconfirmed (no server logs); "
                "governance separation only (no blocking claim)"
            )
            support_ok = all_recs >= min_support_records
        elif test_recs >= min_support_records and all_recs >= min_support_records:
            ev_strength = (
                "High data support for observed pattern (full-period & holdout cells); "
                "explanation is a hypothesis; intervention benefit unmeasured"
            )
            support_ok = True
        elif all_recs >= min_support_records:
            ev_strength = (
                "Moderate data support (full-period records sufficient; limited holdout cells); "
                "explanation is a hypothesis; intervention benefit unmeasured"
            )
            support_ok = True
        else:
            ev_strength = "Low data support (insufficient holdout records — investigate before acting)"
            support_ok = False

        rows.append(
            {
                "profile_id": pid,
                "profile_name": pdef["profile_name"],
                "observable_rule": pdef["observable_rule"],
                "full_period_records": all_recs,
                "full_period_sessions": all_sess,
                "full_period_weighted_eng_rate": obs_all_rate,
                "test_records": test_recs,
                "test_sessions": test_sess,
                "test_observed_weighted_eng_rate": obs_test_rate,
                "test_observed_cell_mean_eng_rate": obs_test_unw,
                "test_cell_iqr_p25": ci_lo,
                "test_cell_iqr_p75": ci_hi,
                "test_rf_pred_cell_mean_rate": pred_rate_unw,
                "test_rf_pred_weighted_rate": pred_rate_w,
                "test_rf_pred_high_eng_group_prob": pred_prob_high,
                "meets_min_support": support_ok,
                "evidence_strength": ev_strength,
                "focus_areas": pdef["focus_areas"],
                "barrier_hypothesis": pdef["barrier_hypothesis"],
                "recommended_action": pdef["recommended_action"],
                "official_links": pdef["official_links"],
                "pilot_kpi": pdef["pilot_kpi"],
                "validation_needed": pdef["validation_needed"],
            }
        )
    return pd.DataFrame(rows)


def build_content_friction_map(
    df_all_active: pd.DataFrame,
    min_cell_records: int = 10,
) -> pd.DataFrame:
    """Create Profile x Content Area matrix across all 6 scoped pages + Disaster Resources."""
    df = df_all_active.copy()
    df["profile_id"] = assign_access_profile(df)
    area_baselines = (
        df[~df["is_suspected_automated"]]
        .groupby("content_area")
        .agg(s=("sessions", "sum"), e=("engaged_sessions", "sum"))
    )
    area_baselines["area_baseline_rate"] = area_baselines["e"] / area_baselines["s"]

    content_areas = [
        ("Homepage", "scoped"),
        ("Press Releases", "scoped"),
        ("Radio", "scoped"),
        ("Product of USA", "scoped"),
        ("Grants and Loans", "scoped"),
        ("Veterans", "scoped"),
        ("Disaster Resources", "supplementary"),
    ]

    friction_hypotheses = {
        ("P1", "Grants and Loans"): (
            "Observed pattern: 60%+ mobile share with 72.6% Row-9 mobile engagement vs 81.3% desktop. "
            "Hypothesis: Dense program eligibility text on small screens may contribute to early exits before handoff (does not establish task failure)."
        ),
        ("P1", "Veterans"): (
            "Observed pattern: 73%+ mobile traffic with 61.9% mobile engagement vs 68.3% desktop, short 58-day coverage, and 11 'Access denied' title rows. "
            "Hypothesis: Permission, routing, or mobile layout friction may interrupt access (requires request/permission log inspection)."
        ),
        ("P1", "Product of USA"): (
            "Observed pattern: Mobile engagement trails desktop (42.8% vs 56.9% Row 9, ~44s vs 221s). "
            "Hypothesis: Regulatory labeling text may be harder to scan on small screens, or mobile users perform quick lookups."
        ),
        ("P1", "Homepage"): (
            "Observed pattern: Mobile engagement (52.6% Row 9) trails desktop (60.3%). "
            "Hypothesis: Smartphone visitors may take longer to locate priority self-service tasks or finish rapid homepage navigation."
        ),
        ("P1", "Press Releases"): (
            "Observed pattern: Mobile engagement is higher than desktop (69.8% vs 46.3% Row 9) with 1.78 views/session. "
            "Hypothesis: Mobile visitors landing directly on releases read full articles without searching."
        ),
        ("P2", "Press Releases"): (
            "Observed pattern: Desktop records 3.00 views/session and 217.9s avg duration alongside 46.3% Row-9 engagement. "
            "Hypothesis: Multi-page browsing or search-filter friction locating older announcements."
        ),
        ("P2", "Radio"): (
            "Observed pattern: Raw US desktop Radio engagement is 10.6%, shifting to 27.4% after screening 586,934 US sub-5s burst sessions. "
            "Hypothesis: Remaining low engagement (~27%) may reflect untracked HTML5 audio plays or RSS lookups without key events."
        ),
        ("P5", "Radio"): (
            "Observed pattern: 110 high-volume burst cells (4.27M sessions, 2.8s avg duration, including Singapore, China, and 22 US <5s burst cells). "
            "Hypothesis: Likely automated polling or media/RSS fetching; unconfirmed without server/CDN logs."
        ),
        ("P1", "Disaster Resources"): (
            "Observed pattern: Supplementary page shows 84.5% Row-9 mobile engagement (15.5% bounce). "
            "Hypothesis: Streamlined emergency layout may support sustained mobile reading (reference pattern for usability testing)."
        ),
    }

    action_map = {
        ("P1", "Grants and Loans"): "Pilot sticky mobile eligibility checklist & 1-tap farmers.gov/grants.gov link; measure outbound_click CTR.",
        ("P1", "Veterans"): "Investigate underlying request, routing, or permission issues behind 'Access denied' titles; pilot mobile resource cards.",
        ("P1", "Product of USA"): "Test collapsible mobile FAQ accordion for meat/poultry labeling rules; measure scroll/download events.",
        ("P1", "Homepage"): "Test surfacing top citizen self-service links higher on mobile viewports; validate via click-through tracking.",
        ("P2", "Press Releases"): "Investigate internal search logs and pilot faceted topic/date filtering; measure search refinement rate.",
        ("P2", "Radio"): "Instrument and test GA4 audio_start, audio_50pct, and transcript_download key events before redesign.",
        ("P5", "Radio"): "Keep flagged cells separated in executive KPIs and investigate burst windows in server/CDN logs.",
        ("P1", "Disaster Resources"): "Retain as supplementary reference pattern and add key-event tracking when instrumenting scoped pages.",
    }

    rows: list[dict[str, Any]] = []
    for pdef in PROFILE_DEFINITIONS:
        pid = pdef["profile_id"]
        pname = pdef["profile_name"]
        for area, scope_st in content_areas:
            sub = df[(df["profile_id"] == pid) & (df["content_area"] == area)]
            n_rec = int(len(sub))
            sess = float(sub["sessions"].sum()) if n_rec else 0.0
            eng = float(sub["engaged_sessions"].sum()) if n_rec else 0.0
            base_rate = float(area_baselines.loc[area, "area_baseline_rate"]) if area in area_baselines.index else None

            if n_rec < min_cell_records or sess <= 0:
                rows.append(
                    {
                        "profile_id": pid,
                        "profile_name": pname,
                        "content_area": area,
                        "scope_status": scope_st,
                        "records": n_rec,
                        "sessions": int(round(sess)),
                        "engagement_rate": None,
                        "avg_duration_s": None,
                        "views_per_session": None,
                        "relative_vs_area_pp": None,
                        "support_status": "Insufficient evidence",
                        "observed_evidence": f"Insufficient data support ({n_rec} active records, {int(round(sess))} sessions; minimum {min_cell_records} records required).",
                        "friction_hypothesis": "Insufficient data support — do not infer friction or effectiveness.",
                        "proposed_action": "Investigate only after collecting additional observations or instrumenting key events.",
                    }
                )
                continue

            eng_rate = eng / sess
            avg_dur = float(np.average(sub["average_session_duration"].fillna(0), weights=sub["sessions"]))
            vps = float(np.average(sub["views_per_session"].fillna(1), weights=sub["sessions"]))
            rel_pp = (eng_rate - base_rate) * 100.0 if base_rate is not None else None
            rel_txt = f"{rel_pp:+.1f} pp vs unflagged page baseline" if rel_pp is not None else "N/A"
            support_lbl = "High data support" if n_rec >= 50 and sess >= 1000 else "Moderate data support"

            hyp = friction_hypotheses.get(
                (pid, area),
                (
                    f"Observed pattern: {eng_rate*100:.1f}% engagement ({rel_txt}). "
                    f"Hypothesis: Reflects aggregate session mix on {area}; investigate whether quick exits represent fast lookups or friction."
                ),
            )
            act = action_map.get(
                (pid, area),
                (
                    f"Investigate {area} layout for {pname} and test milestone key-event tracking "
                    "(outbound_click / file_download) before any major redesign."
                ),
            )

            rows.append(
                {
                    "profile_id": pid,
                    "profile_name": pname,
                    "content_area": area,
                    "scope_status": scope_st,
                    "records": n_rec,
                    "sessions": int(round(sess)),
                    "engagement_rate": round(eng_rate, 4),
                    "avg_duration_s": round(avg_dur, 1),
                    "views_per_session": round(vps, 2),
                    "relative_vs_area_pp": round(rel_pp, 2) if rel_pp is not None else None,
                    "support_status": support_lbl,
                    "observed_evidence": (
                        f"{n_rec:,} active cells | {int(round(sess)):,} sessions | "
                        f"{eng_rate*100:.1f}% engagement ({rel_txt}) | {avg_dur:.1f}s avg duration | {vps:.2f} views/sess"
                    ),
                    "friction_hypothesis": hyp,
                    "proposed_action": act,
                }
            )
    return pd.DataFrame(rows)


def build_recommendation_roadmap() -> pd.DataFrame:
    """Create transparent prioritized staged roadmap framed as testable actions."""
    items = [
        {
            "priority_rank": 1,
            "stage": "1. Immediate Investigation & UX Pilot (0-4 Weeks)",
            "initiative": "Test Mobile Usability & Quick-Action Checklists on Grants & Loans and Veterans",
            "target_profiles": "P1 (US Mobile Visitors)",
            "target_pages": "Grants and Loans, Veterans",
            "owner": "USDA Digital Experience / OCIO Web Team",
            "evidence_strength": "High data support (observed pattern); explanation & intervention unmeasured",
            "supported_reach": "High citizen-service mobile share (60%+ Grants, 73%+ Veterans); 9-13 pp mobile-vs-desktop engagement gap.",
            "implementation_effort": "Low-Medium",
            "data_limitations": "Aggregate GA4 cannot verify downstream application completion on external portals.",
            "kpi": "Validation measure: mobile outbound application-link CTR & bounce comparison vs desktop.",
            "validation_plan": "Test sticky checklist card via pre/post A/B comparison + 5-participant moderated mobile usability check.",
        },
        {
            "priority_rank": 2,
            "stage": "1. Immediate Investigation & Governance (0-4 Weeks)",
            "initiative": "Investigate 'Access Denied' & Corrupted Titles + Formalize Radio Screening Governance",
            "target_profiles": "P5 (Suspected Automated / Anomalous Traffic), P1, P2",
            "target_pages": "Veterans, Product of USA, Radio, Homepage",
            "owner": "USDA Web Analytics & Security Operations",
            "evidence_strength": "High data support (observed cells); cause & bot identity unconfirmed",
            "supported_reach": "4.28M flagged Radio/Press sessions (baseline rule) + 12 'Access denied' cells (11 on Veterans).",
            "implementation_effort": "Low",
            "data_limitations": "GA4 aggregates lack server/CDN logs needed to confirm automated bots or root request errors.",
            "kpi": "Validation measure: 'Access denied' cell count & clear separation of raw vs screened KPIs.",
            "validation_plan": "Investigate underlying request/routing/permission configuration on Veterans and inspect CDN/WAF logs for burst windows.",
        },
        {
            "priority_rank": 3,
            "stage": "2. Small AI-Assisted Pilots (1-3 Months)",
            "initiative": "Pilot Grounded Resource Finder / Plain-Language Assistant on Grants & Product of USA",
            "target_profiles": "P1, P2, P4 (Product of USA US mobile & international visitors)",
            "target_pages": "Grants and Loans, Product of USA, Homepage",
            "owner": "USDA Digital Service & AI Governance Lead",
            "evidence_strength": "Moderate-High data support (observed gap); pilot efficacy untested",
            "supported_reach": "Product of USA mobile engagement gap (42.8% vs 56.9% desktop); high Homepage routing load (5.60M source-reported sessions).",
            "implementation_effort": "Medium",
            "data_limitations": "Pilot must strictly link official USDA.gov pages without inferring legal eligibility.",
            "kpi": "Validation measure: pilot click-through rate to official guides, user feedback rate, 0 hallucinated URLs.",
            "validation_plan": "Run staged sandbox pilot with human-in-the-loop QA and prompt-injection red-teaming.",
        },
        {
            "priority_rank": 4,
            "stage": "3. Measurement & Validation Improvements (1-3 Months)",
            "initiative": "Instrument & Test GA4 Milestone Key Events & Session-Level BigQuery Export",
            "target_profiles": "All Profiles (P1-P5)",
            "target_pages": "All 6 Scoped Pages + Disaster Resources",
            "owner": "USDA GA4 Implementation Team",
            "evidence_strength": "Critical measurement prerequisite (currently uninstrumented)",
            "supported_reach": "Applies to 100% of USDA.gov traffic; directly addresses Radio tracking gap & task-completion blindness.",
            "implementation_effort": "Medium",
            "data_limitations": "Current export has no key-event breakdown, no referral source, and no full YYYY-MM-DD year column.",
            "kpi": "Validation measure: verified firing of outbound_click, file_download, audio_start/50%, and full ISO dates.",
            "validation_plan": "Verify events in GA4 DebugView + run shadow BigQuery session-level validation.",
        },
        {
            "priority_rank": 5,
            "stage": "4. Expansion Contingent on Pilot Evidence (3-6 Months)",
            "initiative": "Test Scaled Faceted Search & Portal Routing Across USDA Sub-Agencies (Gated)",
            "target_profiles": "P2, P4 (Press Releases & broader DAP domains)",
            "target_pages": "Press Releases + DAP-tagged properties (farmers.gov, fsis.usda.gov)",
            "owner": "USDA CIO & Sub-Agency Digital Leads",
            "evidence_strength": "Contingent on Stage 2-3 pilot measurements (untested)",
            "supported_reach": "USDA DAP 30-day footprint spans 30.26M sessions across participating domains (usda.gov = 4.23% of top-30 visits).",
            "implementation_effort": "High",
            "data_limitations": "Requires GSA DAP API v2 credentials and measured ROI from Stage 2-3 pilots before scaling.",
            "kpi": "Validation measure: measured milestone-event rate in participating sub-agency portals during trial.",
            "validation_plan": "Hold formal go/no-go gate review after 90-day Stage 2/3 pilot results.",
        },
    ]
    return pd.DataFrame(items)
