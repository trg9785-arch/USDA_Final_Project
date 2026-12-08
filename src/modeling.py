"""Leakage-free predictive modeling, validation, and driver ranking for USDA aggregate data.

Implements:
- Chronological train/test split by unambiguous iso_date (preserving date groups together).
- Training-only fitting of screening artifacts, top-K country grouping, encoders, and thresholds.
- Regression path (predicting group derived_engagement_rate): Dummy, Ridge baseline,
  and tuned RandomForestRegressor.
- Classification path (predicting high-engagement group indicator): Dummy, LogisticRegression
  baseline, and tuned RandomForestClassifier.
- Unfiltered vs screened comparisons, volume-weighted vs unweighted evaluation,
  threshold sensitivity, and permutation importance over original business factors.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import load_config, resolve_path
from src.traffic_screening import (
    fit_isolation_forest_screening,
    score_with_frozen_screening,
)

MODEL_VERSION = "2.0.0"

ARRIVAL_CATEGORICAL_FEATURES = [
    "content_area",
    "device_category",
    "country_grouped",
    "day_of_week",
]
ARRIVAL_NUMERIC_FEATURES = [
    "is_us",
    "is_weekend",
]
ALL_MODEL_INPUT_COLS = ARRIVAL_CATEGORICAL_FEATURES + ARRIVAL_NUMERIC_FEATURES

LEAKAGE_PROHIBITED_COLS = [
    "average_session_duration",
    "views_per_session",
    "reported_bounce_rate",
    "derived_bounce_rate",
    "event_count",
    "exits",
    "engaged_sessions",
    "active_users",
    "total_users",
    "returning_users",
    "sessions",
]


def prepare_modeling_dataset(
    df_detail: pd.DataFrame,
    min_sessions: int = 10,
    scope_only: bool = True,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Filter to valid modeling grain: active scoped cells with unambiguous valid dates."""
    n_start = len(df_detail)
    df = df_detail.copy()
    if scope_only:
        df = df[df["scope_status"] == "scoped"].copy()
    n_scoped = len(df)

    df = df[df["iso_date"].notna() & (~df["is_ambiguous_date"]) & (~df["is_invalid_calendar_date"])].copy()
    n_dated = len(df)

    df = df[df["sessions"].fillna(0) >= min_sessions].copy()
    df = df[df["derived_engagement_rate"].notna()].copy()
    # Clamp any GA4 cardinality edge case (>1.0) only after recording count, or keep clean [0,1]
    n_engaged_gt = int((df["derived_engagement_rate"] > 1.0).sum())
    df["target_engagement_rate"] = df["derived_engagement_rate"].clip(0.0, 1.0)
    n_final = len(df)

    df["is_us"] = (df["country"] == "United States").astype(int)
    df["is_weekend"] = df["is_weekend"].astype(int)
    df["month"] = df["month"].astype(int)

    exclusion_counts = {
        "raw_detail_records": int(n_start),
        "after_scoped_filter": int(n_scoped),
        "after_unambiguous_date_filter": int(n_dated),
        "after_min_sessions_filter": int(n_final),
        "excluded_ambiguous_or_invalid_date": int(n_scoped - n_dated),
        "excluded_low_or_zero_volume": int(n_dated - n_final),
        "clamped_gt1_rate_rows": n_engaged_gt,
    }
    return df.reset_index(drop=True), exclusion_counts


def chronological_group_split(
    df: pd.DataFrame,
    test_fraction: float = 0.20,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Split chronologically by unique iso_date so all rows from a date stay together."""
    unique_dates = sorted(df["iso_date"].unique())
    n_dates = len(unique_dates)
    split_idx = max(1, int(np.floor(n_dates * (1.0 - test_fraction))))
    train_dates = set(unique_dates[:split_idx])
    test_dates = set(unique_dates[split_idx:])

    train_df = df[df["iso_date"].isin(train_dates)].copy().reset_index(drop=True)
    test_df = df[df["iso_date"].isin(test_dates)].copy().reset_index(drop=True)

    info = {
        "total_unique_dates": n_dates,
        "train_dates_count": len(train_dates),
        "test_dates_count": len(test_dates),
        "train_date_min": min(train_dates),
        "train_date_max": max(train_dates),
        "test_date_min": min(test_dates),
        "test_date_max": max(test_dates),
        "train_records": int(len(train_df)),
        "test_records": int(len(test_df)),
    }
    return train_df, test_df, info


def fit_country_grouper(train_df: pd.DataFrame, top_n: int = 15) -> list[str]:
    """Identify top N countries by training session volume (never peeking at test)."""
    top_countries = (
        train_df.groupby("country")["sessions"]
        .sum()
        .sort_values(ascending=False)
        .head(top_n)
        .index.tolist()
    )
    return [str(c) for c in top_countries]


def apply_country_grouper(df: pd.DataFrame, top_countries: list[str]) -> pd.DataFrame:
    out = df.copy()
    top_set = set(top_countries)
    out["country_grouped"] = np.where(out["country"].isin(top_set), out["country"], "Other")
    return out


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ARRIVAL_CATEGORICAL_FEATURES,
            ),
            ("num", StandardScaler(), ARRIVAL_NUMERIC_FEATURES),
        ],
        remainder="drop",
    )


def date_bootstrap_metric_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    dates: np.ndarray,
    metric_fn,
    n_boot: int = 100,
    random_state: int = 42,
) -> tuple[float, float]:
    """Date-clustered bootstrap 95% confidence interval."""
    rng = np.random.default_rng(random_state)
    unique_d = np.unique(dates)
    date_to_idx = {d: np.where(dates == d)[0] for d in unique_d}
    scores: list[float] = []
    for _ in range(n_boot):
        sampled_d = rng.choice(unique_d, size=len(unique_d), replace=True)
        idx = np.concatenate([date_to_idx[d] for d in sampled_d])
        try:
            scores.append(float(metric_fn(y_true[idx], y_pred[idx])))
        except ValueError:
            continue
    if not scores:
        return float("nan"), float("nan")
    return float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))


def eval_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    weights: np.ndarray | None,
    dates: np.ndarray,
) -> dict[str, Any]:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(root_mean_squared_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    mae_lo, mae_hi = date_bootstrap_metric_ci(y_true, y_pred, dates, mean_absolute_error)
    rmse_lo, rmse_hi = date_bootstrap_metric_ci(y_true, y_pred, dates, root_mean_squared_error)
    res: dict[str, Any] = {
        "mae": mae,
        "mae_ci95": [mae_lo, mae_hi],
        "rmse": rmse,
        "rmse_ci95": [rmse_lo, rmse_hi],
        "r2": r2,
    }
    if weights is not None:
        res["weighted_mae"] = float(mean_absolute_error(y_true, y_pred, sample_weight=weights))
        res["weighted_rmse"] = float(root_mean_squared_error(y_true, y_pred, sample_weight=weights))
        res["weighted_r2"] = float(r2_score(y_true, y_pred, sample_weight=weights))
    return res


def eval_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    y_pred: np.ndarray,
    weights: np.ndarray | None = None,
) -> dict[str, Any]:
    has_both = len(np.unique(y_true)) > 1
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()
    res: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if has_both else None,
        "pr_auc": float(average_precision_score(y_true, y_prob)) if has_both else None,
        "brier_score": float(brier_score_loss(y_true, y_prob)),
        "confusion_matrix_tn_fp_fn_tp": [cm[0][0], cm[0][1], cm[1][0], cm[1][1]],
    }
    if weights is not None:
        res["weighted_accuracy"] = float(accuracy_score(y_true, y_pred, sample_weight=weights))
        res["weighted_brier"] = float(brier_score_loss(y_true, y_prob, sample_weight=weights))
    return res


def run_modeling_suite(
    df_detail: pd.DataFrame,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute full modeling, screening comparison, tuning, and validation pipeline."""
    cfg = cfg or load_config()
    rs = int(cfg["modeling"]["random_state"])
    min_sess = int(cfg["modeling"]["min_group_sessions"])
    test_frac = float(cfg["modeling"]["test_fraction_by_date"])

    df_model, exclusions = prepare_modeling_dataset(df_detail, min_sessions=min_sess, scope_only=True)
    train_raw, test_raw, split_info = chronological_group_split(df_model, test_fraction=test_frac)

    # Fit traffic screening strictly on training data, then score both splits
    t0_screen = time.perf_counter()
    screen_artifacts = fit_isolation_forest_screening(
        train_raw,
        contamination=float(cfg["traffic_screening"]["isolation_forest_contamination"]),
        random_state=rs,
    )
    train_screen = score_with_frozen_screening(train_raw, screen_artifacts, preset="baseline")
    test_screen = score_with_frozen_screening(test_raw, screen_artifacts, preset="baseline")
    train_raw["is_suspected_automated"] = train_screen["is_suspected_automated"].values
    test_raw["is_suspected_automated"] = test_screen["is_suspected_automated"].values
    screen_runtime_s = time.perf_counter() - t0_screen

    # Fit country grouper strictly on training split
    top_countries = fit_country_grouper(train_raw, top_n=15)
    train_all = apply_country_grouper(train_raw, top_countries)
    test_all = apply_country_grouper(test_raw, top_countries)

    train_clean = train_all[~train_all["is_suspected_automated"]].copy().reset_index(drop=True)
    test_clean = test_all[~test_all["is_suspected_automated"]].copy().reset_index(drop=True)

    # Binary classification threshold derived strictly from training median of clean data
    cls_threshold = float(train_clean["target_engagement_rate"].median())

    def _fit_and_eval_variant(
        tr: pd.DataFrame,
        te: pd.DataFrame,
        variant_name: str,
        threshold: float,
    ) -> dict[str, Any]:
        X_tr = tr[ALL_MODEL_INPUT_COLS]
        X_te = te[ALL_MODEL_INPUT_COLS]
        y_tr_reg = tr["target_engagement_rate"].to_numpy(dtype=float)
        y_te_reg = te["target_engagement_rate"].to_numpy(dtype=float)
        w_tr = tr["sessions"].to_numpy(dtype=float)
        w_te = te["sessions"].to_numpy(dtype=float)
        d_tr = tr["iso_date"].to_numpy()
        d_te = te["iso_date"].to_numpy()

        # Regression models
        dummy_reg = DummyRegressor(strategy="mean").fit(X_tr, y_tr_reg)
        ridge_pipe = Pipeline(
            [("prep", build_preprocessor()), ("model", Ridge(alpha=1.0, random_state=rs))]
        ).fit(X_tr, y_tr_reg)

        rf_reg_pipe = Pipeline(
            [("prep", build_preprocessor()), ("model", RandomForestRegressor(random_state=rs, n_jobs=4))]
        )
        reg_param_dist = {
            "model__n_estimators": [100, 150, 200],
            "model__max_depth": [4, 6, 8, 10],
            "model__min_samples_leaf": [15, 30, 50, 80],
            "model__max_features": ["sqrt", 0.5, 0.8],
        }
        cv = GroupKFold(n_splits=3)
        t_reg = time.perf_counter()
        print(f"  [{variant_name}] Tuning RandomForestRegressor...", flush=True)
        reg_search = RandomizedSearchCV(
            rf_reg_pipe,
            param_distributions=reg_param_dist,
            n_iter=6,
            cv=cv,
            scoring="neg_mean_absolute_error",
            random_state=rs,
            n_jobs=1,
        )
        reg_search.fit(X_tr, y_tr_reg, groups=d_tr)
        reg_runtime_s = time.perf_counter() - t_reg
        best_rf_reg = reg_search.best_estimator_

        reg_results = {
            "dummy_mean": eval_regression_metrics(y_te_reg, dummy_reg.predict(X_te), w_te, d_te),
            "ridge_baseline": eval_regression_metrics(y_te_reg, ridge_pipe.predict(X_te), w_te, d_te),
            "tuned_random_forest": eval_regression_metrics(
                y_te_reg, np.clip(best_rf_reg.predict(X_te), 0.0, 1.0), w_te, d_te
            ),
            "rf_best_params": {k.replace("model__", ""): v for k, v in reg_search.best_params_.items()},
            "rf_cv_best_mae": float(-reg_search.best_score_),
            "rf_tuning_runtime_s": round(reg_runtime_s, 2),
        }

        # Classification models (high engagement >= threshold)
        y_tr_cls = (y_tr_reg >= threshold).astype(int)
        y_te_cls = (y_te_reg >= threshold).astype(int)

        dummy_cls = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr_cls)
        logit_pipe = Pipeline(
            [
                ("prep", build_preprocessor()),
                ("model", LogisticRegression(max_iter=1000, random_state=rs)),
            ]
        ).fit(X_tr, y_tr_cls)

        rf_cls_pipe = Pipeline(
            [("prep", build_preprocessor()), ("model", RandomForestClassifier(random_state=rs, n_jobs=4))]
        )
        cls_param_dist = {
            "model__n_estimators": [100, 150, 200],
            "model__max_depth": [4, 6, 8, 10],
            "model__min_samples_leaf": [15, 30, 50, 80],
            "model__max_features": ["sqrt", 0.5, 0.8],
            "model__class_weight": [None, "balanced"],
        }
        t_cls = time.perf_counter()
        print(f"  [{variant_name}] Tuning RandomForestClassifier...", flush=True)
        cls_search = RandomizedSearchCV(
            rf_cls_pipe,
            param_distributions=cls_param_dist,
            n_iter=6,
            cv=cv,
            scoring="roc_auc",
            random_state=rs,
            n_jobs=1,
        )
        cls_search.fit(X_tr, y_tr_cls, groups=d_tr)
        cls_runtime_s = time.perf_counter() - t_cls
        best_rf_cls = cls_search.best_estimator_

        cls_results = {
            "threshold": threshold,
            "train_positive_rate": float(y_tr_cls.mean()),
            "test_positive_rate": float(y_te_cls.mean()),
            "dummy_most_frequent": eval_classification_metrics(
                y_te_cls, dummy_cls.predict_proba(X_te)[:, 1], dummy_cls.predict(X_te), w_te
            ),
            "logistic_baseline": eval_classification_metrics(
                y_te_cls, logit_pipe.predict_proba(X_te)[:, 1], logit_pipe.predict(X_te), w_te
            ),
            "tuned_random_forest": eval_classification_metrics(
                y_te_cls, best_rf_cls.predict_proba(X_te)[:, 1], best_rf_cls.predict(X_te), w_te
            ),
            "rf_best_params": {k.replace("model__", ""): v for k, v in cls_search.best_params_.items()},
            "rf_cv_best_roc_auc": float(cls_search.best_score_),
            "rf_tuning_runtime_s": round(cls_runtime_s, 2),
        }

        return {
            "variant": variant_name,
            "train_rows": int(len(tr)),
            "test_rows": int(len(te)),
            "regression": reg_results,
            "classification": cls_results,
            "fitted_rf_reg": best_rf_reg,
            "fitted_rf_cls": best_rf_cls,
            "fitted_ridge": ridge_pipe,
            "fitted_logit": logit_pipe,
        }

    screened_res = _fit_and_eval_variant(train_clean, test_clean, "screened_unflagged", cls_threshold)
    unfiltered_res = _fit_and_eval_variant(train_all, test_all, "unfiltered_all", cls_threshold)

    # Permutation importance on untouched screened test set (permuting original business factors!)
    X_te_clean = test_clean[ALL_MODEL_INPUT_COLS]
    y_te_reg_clean = test_clean["target_engagement_rate"].to_numpy(dtype=float)
    y_te_cls_clean = (y_te_reg_clean >= cls_threshold).astype(int)

    print("  Computing held-out permutation importance...", flush=True)
    perm_reg = permutation_importance(
        screened_res["fitted_rf_reg"],
        X_te_clean,
        y_te_reg_clean,
        n_repeats=10,
        random_state=rs,
        scoring="neg_mean_absolute_error",
        n_jobs=1,
    )
    perm_cls = permutation_importance(
        screened_res["fitted_rf_cls"],
        X_te_clean,
        y_te_cls_clean,
        n_repeats=10,
        random_state=rs,
        scoring="roc_auc",
        n_jobs=1,
    )

    driver_rows = []
    for i, feat in enumerate(ALL_MODEL_INPUT_COLS):
        driver_rows.append(
            {
                "feature": feat,
                "reg_mae_importance_mean": float(perm_reg.importances_mean[i]),
                "reg_mae_importance_std": float(perm_reg.importances_std[i]),
                "cls_auc_importance_mean": float(perm_cls.importances_mean[i]),
                "cls_auc_importance_std": float(perm_cls.importances_std[i]),
            }
        )
    driver_df = pd.DataFrame(driver_rows).sort_values("reg_mae_importance_mean", ascending=False).reset_index(drop=True)
    driver_df["rank"] = np.arange(1, len(driver_df) + 1)

    # Classification threshold sensitivity on screened data
    thresh_sens = []
    for thr in [0.40, 0.50, round(cls_threshold, 4), 0.60]:
        y_tr_t = (train_clean["target_engagement_rate"] >= thr).astype(int)
        y_te_t = (test_clean["target_engagement_rate"] >= thr).astype(int)
        rf_tmp = Pipeline(
            [
                ("prep", build_preprocessor()),
                (
                    "model",
                    RandomForestClassifier(
                        **screened_res["classification"]["rf_best_params"],
                        random_state=rs,
                        n_jobs=4,
                    ),
                ),
            ]
        ).fit(train_clean[ALL_MODEL_INPUT_COLS], y_tr_t)
        probs = rf_tmp.predict_proba(X_te_clean)[:, 1]
        preds = rf_tmp.predict(X_te_clean)
        thresh_sens.append(
            {
                "threshold": float(thr),
                "test_positive_rate": float(y_te_t.mean()),
                "roc_auc": float(roc_auc_score(y_te_t, probs)),
                "balanced_accuracy": float(balanced_accuracy_score(y_te_t, preds)),
                "f1": float(f1_score(y_te_t, preds, zero_division=0)),
            }
        )

    # Save test predictions for downstream profile / calibration / subgroup inspection
    test_eval_df = test_clean.copy()
    test_eval_df["pred_engagement_rate_rf"] = np.clip(screened_res["fitted_rf_reg"].predict(X_te_clean), 0.0, 1.0)
    test_eval_df["pred_engagement_rate_ridge"] = screened_res["fitted_ridge"].predict(X_te_clean)
    test_eval_df["pred_prob_high_eng_rf"] = screened_res["fitted_rf_cls"].predict_proba(X_te_clean)[:, 1]
    test_eval_df["actual_high_eng"] = y_te_cls_clean

    return {
        "model_version": MODEL_VERSION,
        "exclusions": exclusions,
        "split_info": split_info,
        "screen_runtime_s": round(screen_runtime_s, 2),
        "top_countries": top_countries,
        "classification_threshold": cls_threshold,
        "screened": screened_res,
        "unfiltered": unfiltered_res,
        "driver_rankings": driver_df,
        "threshold_sensitivity": thresh_sens,
        "test_predictions_df": test_eval_df,
        "screen_artifacts": screen_artifacts,
        "train_clean_df": train_clean,
        "test_clean_df": test_clean,
    }


def save_modeling_outputs(bundle: dict[str, Any]) -> None:
    """Persist trained pipelines, metadata, metrics report, and driver rankings."""
    models_dir = resolve_path("models")
    models_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir = resolve_path("outputs")
    outputs_dir.mkdir(parents=True, exist_ok=True)
    proc_dir = resolve_path("data_processed")
    proc_dir.mkdir(parents=True, exist_ok=True)

    # Save trusted model bundle for Streamlit app (no refit on app rerun)
    app_model_bundle = {
        "model_version": bundle["model_version"],
        "rf_regressor": bundle["screened"]["fitted_rf_reg"],
        "ridge_baseline": bundle["screened"]["fitted_ridge"],
        "rf_classifier": bundle["screened"]["fitted_rf_cls"],
        "logit_baseline": bundle["screened"]["fitted_logit"],
        "top_countries": bundle["top_countries"],
        "classification_threshold": bundle["classification_threshold"],
        "input_cols": ALL_MODEL_INPUT_COLS,
        "supported_content_areas": sorted(bundle["train_clean_df"]["content_area"].unique().tolist()),
        "supported_devices": sorted(bundle["train_clean_df"]["device_category"].unique().tolist()),
        "split_info": bundle["split_info"],
    }
    joblib.dump(app_model_bundle, models_dir / "usda_engagement_models.joblib")
    joblib.dump(bundle["screen_artifacts"], models_dir / "screening_artifacts.joblib")

    bundle["driver_rankings"].to_csv(outputs_dir / "driver_rankings.csv", index=False)
    bundle["test_predictions_df"].to_parquet(proc_dir / "test_predictions.parquet", index=False)

    # JSON summary without non-serializable estimator objects
    summary = {
        "model_version": bundle["model_version"],
        "exclusions": bundle["exclusions"],
        "split_info": bundle["split_info"],
        "screen_runtime_s": bundle["screen_runtime_s"],
        "top_countries": bundle["top_countries"],
        "classification_threshold": bundle["classification_threshold"],
        "screened": {
            "train_rows": bundle["screened"]["train_rows"],
            "test_rows": bundle["screened"]["test_rows"],
            "regression": bundle["screened"]["regression"],
            "classification": bundle["screened"]["classification"],
        },
        "unfiltered": {
            "train_rows": bundle["unfiltered"]["train_rows"],
            "test_rows": bundle["unfiltered"]["test_rows"],
            "regression": bundle["unfiltered"]["regression"],
            "classification": bundle["unfiltered"]["classification"],
        },
        "threshold_sensitivity": bundle["threshold_sensitivity"],
    }
    (outputs_dir / "modeling_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
