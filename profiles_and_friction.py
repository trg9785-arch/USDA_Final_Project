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
        "profile_name": "Domestic Mobile Citizen-Service Seekers",
        "observable_rule": "country == 'United States' AND device_category == 'mobile' AND unflagged",
        "focus_areas": "Grants and Loans, Veterans, Homepage, Press Releases (plus Disaster Resources)",
        "barrier_hypothesis": (
            "Hypothesis: Smartphone visitors navigating dense federal program text and multi-link "
            "eligibility pages may experience small-screen reading fatigue or drop off at external portal handoffs."
        ),
        "recommended_action": (
            "Deploy mobile-first sticky action checklists, collapsible plain-language eligibility summaries, "
            "and direct one-tap routing to farmers.gov / grants.gov."
        ),
        "official_links": "https://www.usda.gov/topics/grants-and-loans | https://www.usda.gov/topics/veterans",
        "pilot_kpi": "Outbound application-portal click-through rate & mobile scroll/checklist completion.",
        "validation_needed": "Instrument GA4 outbound_click & file_download events; run 5-user mobile usability test.",
    },
    {
        "profile_id": "P2",
        "profile_name": "Domestic Desktop Deep-Workflow Visitors",
        "observable_rule": "country == 'United States' AND device_category == 'desktop' AND unflagged",
        "focus_areas": "Homepage, Press Releases, Product of USA, Grants and Loans",
        "barrier_hypothesis": (
            "Hypothesis: Desktop visitors on Press Releases (higher views/session, lower engagement than mobile) "
            "and Radio (low engagement rate) may struggle with topic search filtering or untracked quick lookups."
        ),
        "recommended_action": (
            "Add faceted topic/date search on Press Releases, printable comparison tables on Grants & Loans, "
            "and HTML5 audio_start/progress tracking on Radio."
        ),
        "official_links": "https://www.usda.gov/media/press-releases | https://www.usda.gov/media/radio",
        "pilot_kpi": "Site-search refinement rate & audio_start / PDF download milestone completion.",
        "validation_needed": "Analyze internal search query logs and instrument media/download key events.",
    },
    {
        "profile_id": "P3",
        "profile_name": "Domestic Tablet Visitors",
        "observable_rule": "country == 'United States' AND device_category == 'tablet' AND unflagged",
        "focus_areas": "Homepage, Grants and Loans, Press Releases",
        "barrier_hypothesis": (
            "Hypothesis: Low-volume segment where responsive breakpoints between mobile and desktop layouts "
            "can inconsistently hide navigation menus or table columns."
        ),
        "recommended_action": (
            "Verify USWDS responsive tablet breakpoint rendering across top 6 pages during standard QA."
        ),
        "official_links": "https://www.usda.gov/",
        "pilot_kpi": "Tablet layout accessibility pass rate & bounce rate parity with desktop.",
        "validation_needed": "Cross-viewport QA audit (768px-1024px) before targeted investments due to small volume.",
    },
    {
        "profile_id": "P4",
        "profile_name": "International Unflagged Visitors",
        "observable_rule": "country != 'United States' AND unflagged",
        "focus_areas": "Homepage, Press Releases, Product of USA, Radio (unflagged)",
        "barrier_hypothesis": (
            "Hypothesis: International trade, regulatory, and research audiences seeking Product of USA labeling "
            "guidance or press updates may face English-only terminology or unclear export applicability."
        ),
        "recommended_action": (
            "Provide concise regulatory scope callouts (domestic vs export labeling) and multilingual key-page summaries; "
            "do NOT block or conflate with automated scrapers."
        ),
        "official_links": "https://www.usda.gov/usa | https://www.usda.gov/media/press-releases",
        "pilot_kpi": "Guidance PDF downloads and glossary/FAQ interaction rate among non-US unflagged sessions.",
        "validation_needed": "Separate legitimate global traffic from burst anomalies using multi-signal rules + CDN logs.",
    },
    {
        "profile_id": "P5",
        "profile_name": "Suspected Automated / Burst Traffic",
        "observable_rule": "is_suspected_automated == True (multi-signal volume/duration/shallow/bounce burst)",
        "focus_areas": "Radio (primary), Press Releases (minor)",
        "barrier_hypothesis": (
            "Not a human usability barrier: high-volume rapid hits (e.g., Radio bursts averaging <5s with "
            "single-page views) represent likely automated scraping, monitoring, or RSS/audio harvesting."
        ),
        "recommended_action": (
            "Maintain reversible traffic-quality screening flags in executive dashboards and verify "
            "patterns against server/CDN user-agent and WAF logs before UX spend."
        ),
        "official_links": "https://www.usda.gov/media/radio",
        "pilot_kpi": "Share of burst traffic verified in CDN/WAF telemetry & reduction in metric distortion.",
        "validation_needed": "Correlate flagged date-country windows with server/CDN user-agent and request-rate logs.",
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
            ev_strength = "Moderate (Multi-signal aggregate anomaly; unconfirmed without server logs)"
            support_ok = all_recs >= min_support_records
        elif test_recs >= min_support_records and all_recs >= min_support_records:
            ev_strength = "Strong (High out-of-sample record & session support)"
            support_ok = True
        elif all_recs >= min_support_records:
            ev_strength = "Moderate (Good full-period support; limited test-window records)"
            support_ok = True
        else:
            ev_strength = "Low (Insufficient out-of-sample support — priority for targeted verification)"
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
            "High mobile share (60%+) with 72.6% Row-9 mobile engagement vs 81.3% desktop; "
            "dense program eligibility text on small screens may cause drop-offs before portal handoff."
        ),
        ("P1", "Veterans"): (
            "73%+ mobile traffic with 61.9% mobile engagement vs 68.3% desktop; short 58-day coverage "
            "plus 11 'Access denied' title rows warrant mobile routing and broken-link checks."
        ),
        ("P1", "Product of USA"): (
            "Mobile engagement trails desktop sharply (42.8% vs 56.9% Row 9, ~44s vs 221s); "
            "regulatory compliance text may be hard to scan on mobile."
        ),
        ("P1", "Homepage"): (
            "Mobile engagement (52.6% Row 9) trails desktop (60.3%); smartphone visitors may struggle "
            "to locate top citizen-service links immediately."
        ),
        ("P1", "Press Releases"): (
            "Mobile engagement is strong (69.8% Row 9) with 1.78 views/session; users appear to read "
            "targeted news stories directly from mobile links."
        ),
        ("P2", "Press Releases"): (
            "Desktop records 3.00 views/session and 217.9s avg duration yet only 46.3% engagement; "
            "suggests multi-page browsing or search friction locating older announcements."
        ),
        ("P2", "Radio"): (
            "Raw US desktop Radio engagement is 10.6%, rising to 27.4% after screening 586,934 US sub-5s "
            "burst sessions; remaining low engagement (~27%) likely reflects untracked audio plays/RSS lookups."
        ),
        ("P5", "Radio"): (
            "Not a human usability barrier: 110 high-volume burst cells (4.27M sessions, 2.8s avg duration, "
            "including Singapore, China, and 22 US <5s burst cells) warrant CDN/WAF log verification."
        ),
        ("P1", "Disaster Resources"): (
            "Supplementary page shows strong mobile engagement (84.5% Row 9, 15.5% bounce); "
            "useful benchmark for streamlined mobile emergency navigation."
        ),
    }

    action_map = {
        ("P1", "Grants and Loans"): "Add sticky mobile eligibility summary & 1-tap farmers.gov/grants.gov CTA.",
        ("P1", "Veterans"): "Audit 'Access denied' redirects; add mobile-first military-to-ag resource cards.",
        ("P1", "Product of USA"): "Add collapsible mobile FAQ accordion for meat/poultry labeling compliance.",
        ("P1", "Homepage"): "Surface top 4 citizen self-service tasks above the fold on mobile viewports.",
        ("P2", "Press Releases"): "Add faceted topic/date filtering and keyword search refinement.",
        ("P2", "Radio"): "Instrument GA4 audio_start, audio_50pct, and transcript_download events.",
        ("P5", "Radio"): "Keep flagged traffic separated in executive KPIs; verify bursts against server/CDN logs.",
        ("P1", "Disaster Resources"): "Preserve as mobile-first emergency UX reference pattern.",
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
                        "observed_evidence": f"Insufficient evidence ({n_rec} active records, {int(round(sess))} sessions; minimum {min_cell_records} records required).",
                        "friction_hypothesis": "Insufficient evidence — do not infer friction.",
                        "proposed_action": "Collect additional observations or instrument page-level events before intervening.",
                    }
                )
                continue

            eng_rate = eng / sess
            avg_dur = float(np.average(sub["average_session_duration"].fillna(0), weights=sub["sessions"]))
            vps = float(np.average(sub["views_per_session"].fillna(1), weights=sub["sessions"]))
            rel_pp = (eng_rate - base_rate) * 100.0 if base_rate is not None else None
            rel_txt = f"{rel_pp:+.1f} pp vs unflagged page baseline" if rel_pp is not None else "N/A"
            support_lbl = "Strong" if n_rec >= 50 and sess >= 1000 else "Moderate"

            hyp = friction_hypotheses.get(
                (pid, area),
                (
                    f"Hypothesis: Observed engagement ({eng_rate*100:.1f}%, {rel_txt}) reflects aggregate "
                    f"session mix on {area}; verify whether quick exits represent fast lookups or friction."
                ),
            )
            act = action_map.get(
                (pid, area),
                (
                    f"Review {area} content hierarchy for {pname} and add milestone click tracking "
                    "(outbound_click / download) before major redesign."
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
    """Create transparent prioritized staged roadmap with owners, evidence, KPIs, and validation."""
    items = [
        {
            "priority_rank": 1,
            "stage": "1. Immediate Content & Navigation (0-4 Weeks)",
            "initiative": "Mobile Usability Audit & Quick-Action Checklists on Grants & Loans and Veterans",
            "target_profiles": "P1 (Domestic Mobile Citizen-Service Seekers)",
            "target_pages": "Grants and Loans, Veterans",
            "owner": "USDA Digital Experience / OCIO Web Team",
            "evidence_strength": "Strong",
            "supported_reach": "High citizen-service mobile share (60%+ Grants, 73%+ Veterans); 9-13 pp mobile-vs-desktop engagement gap.",
            "implementation_effort": "Low-Medium",
            "data_limitations": "Aggregate GA4 cannot verify downstream application completion on external portals.",
            "kpi": "Mobile outbound application-link CTR & bounce-rate gap vs desktop.",
            "validation_plan": "Pre/post A/B test on checklist card placement + 5-participant moderated mobile usability check.",
        },
        {
            "priority_rank": 2,
            "stage": "1. Immediate Content & Navigation (0-4 Weeks)",
            "initiative": "Resolve 'Access Denied' & Corrupted Page Titles + Radio Bot-Screening Governance",
            "target_profiles": "P5 (Suspected Automated Bursts), P1, P2",
            "target_pages": "Veterans, Product of USA, Radio, Homepage",
            "owner": "USDA Web Analytics & Security Operations",
            "evidence_strength": "Strong",
            "supported_reach": "4.28M flagged Radio/Press sessions (baseline rule) + 12 'Access denied' cells (11 on Veterans).",
            "implementation_effort": "Low",
            "data_limitations": "GA4 aggregates lack user-agent/IP headers needed to confirm automated bots.",
            "kpi": "Reduction in 'Access denied' hits; executive dashboard separation of raw vs screened metrics.",
            "validation_plan": "Cross-reference flagged date-country windows against CDN/WAF logs; fix broken Veterans permission redirects.",
        },
        {
            "priority_rank": 3,
            "stage": "2. Small AI-Assisted Pilots (1-3 Months)",
            "initiative": "Grounded Guided Resource Finder / Plain-Language Assistant Pilot on Grants & Product of USA",
            "target_profiles": "P1, P2, P4 (Product of USA mobile/international)",
            "target_pages": "Grants and Loans, Product of USA, Homepage",
            "owner": "USDA Digital Service & AI Governance Lead",
            "evidence_strength": "Moderate-Strong",
            "supported_reach": "Product of USA mobile engagement gap (42.8% vs 56.9% desktop); high Homepage routing load (5.60M Row-9 sessions).",
            "implementation_effort": "Medium",
            "data_limitations": "Pilot must strictly link official USDA.gov pages without inferring legal eligibility.",
            "kpi": "Assisted click-through to official program guides; thumbs-up helpfulness rating >= 80%; 0 hallucinated URLs.",
            "validation_plan": "Staged sandbox pilot with human-in-the-loop QA and prompt-injection red-teaming.",
        },
        {
            "priority_rank": 4,
            "stage": "3. Measurement & Validation Improvements (1-3 Months)",
            "initiative": "Instrument GA4 Milestone Key Events & Session-Level BigQuery Export",
            "target_profiles": "All Profiles (P1-P5)",
            "target_pages": "All 6 Scoped Pages + Disaster Resources",
            "owner": "USDA GA4 Implementation Team",
            "evidence_strength": "Critical Prerequisite",
            "supported_reach": "Applies to 100% of USDA.gov traffic; directly resolves Radio tracking gap & task-success blindness.",
            "implementation_effort": "Medium",
            "data_limitations": "Current export has no key-event breakdown, no referral source, and no full YYYY-MM-DD year column.",
            "kpi": "100% coverage of outbound_click, file_download, audio_start/50%, and full ISO timestamps.",
            "validation_plan": "GA4 DebugView verification + shadow BigQuery session-level model training.",
        },
        {
            "priority_rank": 5,
            "stage": "4. Expansion Contingent on Pilot Evidence (3-6 Months)",
            "initiative": "Scale Faceted Search & Personalized Portal Routing Across USDA Sub-Agencies",
            "target_profiles": "P2, P4 (Press Releases & broader DAP domains)",
            "target_pages": "Press Releases + DAP-tagged properties (farmers.gov, fsis.usda.gov)",
            "owner": "USDA CIO & Sub-Agency Digital Leads",
            "evidence_strength": "Contingent on Stage 2-3",
            "supported_reach": "USDA DAP 30-day footprint spans 30.26M+ sessions across 30+ domains (usda.gov is ~4.4% of top-30 visits).",
            "implementation_effort": "High",
            "data_limitations": "Requires GSA DAP API v2 credentials and pilot ROI validation from Stage 2.",
            "kpi": "Verified task-completion lift across participating sub-agency portals.",
            "validation_plan": "Go/no-go gate review after 90-day Stage 2/3 pilot metrics.",
        },
    ]
    return pd.DataFrame(items)
