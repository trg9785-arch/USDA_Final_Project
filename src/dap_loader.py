"""GSA Digital Analytics Program (DAP) data loader and API v2 adapter."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from src.config import resolve_path


@dataclass(frozen=True)
class DapCoverageStatus:
    """Documents exact DAP coverage and any missing historical API credentials."""

    has_snapshots: bool
    retrieved_utc: str | None
    files_available: list[str]
    historical_api_configured: bool
    coverage_statement: str
    acquisition_note: str


def load_dap_manifest(manifest_path: Path | None = None) -> dict[str, Any] | None:
    """Load saved DAP manifest JSON if present."""
    path = manifest_path or resolve_path("data_external/dap_source_manifest.json")
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def get_dap_coverage_status(manifest: dict[str, Any] | None = None) -> DapCoverageStatus:
    """Summarize exact available DAP snapshots and historical coverage gaps."""
    manifest = manifest if manifest is not None else load_dap_manifest()
    if not manifest or not manifest.get("files"):
        return DapCoverageStatus(
            has_snapshots=False,
            retrieved_utc=None,
            files_available=[],
            historical_api_configured=False,
            coverage_statement=(
                "No GSA DAP snapshots are currently loaded in data_external/dap_agriculture/."
            ),
            acquisition_note=(
                "Run `python scripts/fetch_dap_data.py` with network access to pull public "
                "analytics.usa.gov/data/agriculture snapshots, or configure a free api.data.gov "
                "key for historical series via https://api.gsa.gov/analytics/dap/v2.0/."
            ),
        )
    files = [f["filename"] for f in manifest.get("files", [])]
    hist = manifest.get("historical_api_status", {})
    return DapCoverageStatus(
        has_snapshots=True,
        retrieved_utc=manifest.get("retrieved_utc"),
        files_available=files,
        historical_api_configured=bool(hist.get("api_key_configured", False)),
        coverage_statement=(
            "Public GSA DAP snapshots cover USDA properties participating in the federal "
            "Digital Analytics Program (not all USDA websites, and distinct from the six "
            "scoped USDA.gov pages). Static snapshots cover rolling/recent windows (e.g., "
            "today, 7-day, 30-day) rather than full calendar-year 2026."
        ),
        acquisition_note=str(hist.get("note", "")),
    )


def load_dap_report_json(filename: str) -> dict[str, Any] | None:
    """Load a saved DAP JSON snapshot from data_external/dap_agriculture/."""
    path = resolve_path(f"data_external/dap_agriculture/{filename}")
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def load_dap_report_csv(filename: str) -> pd.DataFrame | None:
    """Load a saved DAP CSV snapshot from data_external/dap_agriculture/."""
    path = resolve_path(f"data_external/dap_agriculture/{filename}")
    if not path.exists():
        return None
    return pd.read_csv(path)


def fetch_dap_api_v2(
    report_name: str,
    api_key: str,
    after: str,
    before: str,
    agency: str = "agriculture",
    limit: int = 1000,
    timeout: int = 20,
) -> pd.DataFrame:
    """Official GSA DAP API v2.0 adapter for historical multi-month USDA reports.

    Documented endpoint:
      https://api.gsa.gov/analytics/dap/v2.0/agencies/{agency}/reports/{report_name}/data
    Requires a free api.data.gov key passed via `x-api-key` header.
    """
    if not api_key or "YOUR_" in api_key:
        raise ValueError("A valid api.data.gov key is required for GSA DAP API v2.0 queries.")

    url = f"https://api.gsa.gov/analytics/dap/v2.0/agencies/{agency}/reports/{report_name}/data"
    params = {"after": after, "before": before, "limit": limit}
    headers = {"x-api-key": api_key}
    resp = requests.get(url, params=params, headers=headers, timeout=timeout)
    resp.raise_for_status()
    payload = resp.json()
    if not isinstance(payload, list):
        raise ValueError(f"Unexpected DAP API response structure: {type(payload).__name__}")
    return pd.DataFrame(payload)
