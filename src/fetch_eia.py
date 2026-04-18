"""Fetch EIA-930 daily region demand data.

Uses the v2 electricity/rto/daily-region-data endpoint. Paginates through
the API in 5000-row windows and writes a parquet + csv cache.

Usage:
    python -m src.fetch_eia --start 2020-01-01 --end 2026-01-01
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm

from .config import EIA_API_KEY, EIA_BASE_URL, RAW_EIA_DIR


def _get_with_retry(
    url: str,
    params: dict,
    max_retries: int = 6,
    base_backoff: float = 2.0,
    timeout: int = 120,
) -> dict:
    """GET with exponential backoff for the EIA API (which 502s under load)."""
    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            resp = requests.get(url, params=params, timeout=timeout)
            if resp.status_code == 200:
                return resp.json()
            if resp.status_code in (429, 500, 502, 503, 504):
                last_err = RuntimeError(f"status {resp.status_code}")
            else:
                resp.raise_for_status()
        except (requests.Timeout, requests.ConnectionError) as e:
            last_err = e
        wait = base_backoff * (2 ** attempt)
        time.sleep(wait)
    raise RuntimeError(f"EIA request failed after {max_retries} retries: {last_err}")


def fetch_demand(
    start: str = "2020-01-01",
    end: str = "2026-01-01",
    facet_type: str = "D",
    timezone: str | None = "Eastern",
    page_size: int = 5000,
    api_key: str | None = None,
) -> pd.DataFrame:
    """Pull daily demand (type=D) rows from the EIA v2 RTO endpoint.

    The endpoint returns one row per (date, respondent, type, timezone) — i.e.
    the same daily total re-aggregated under 5 different timezone cutoffs
    (Arizona/Central/Eastern/Mountain/Pacific). We pin to a single timezone
    server-side (default "Eastern") so the payload is ~5x smaller and the
    downstream frame has one row per (date, respondent).
    """
    key = api_key or EIA_API_KEY
    if not key:
        raise RuntimeError(
            "EIA_API_KEY not set. Put it in a .env file or pass --api-key."
        )

    params: dict = {
        "api_key": key,
        "frequency": "daily",
        "data[0]": "value",
        "facets[type][]": facet_type,
        "start": start,
        "end": end,
        "sort[0][column]": "period",
        "sort[0][direction]": "desc",
        "length": page_size,
    }
    if timezone:
        params["facets[timezone][]"] = timezone

    rows: list[dict] = []
    offset = 0
    total_expected: int | None = None
    pbar = tqdm(desc="EIA pages", unit="page")
    while True:
        params["offset"] = offset
        payload = _get_with_retry(EIA_BASE_URL, params)
        response = payload.get("response", {}) if isinstance(payload, dict) else {}
        batch = response.get("data", [])
        if total_expected is None and "total" in response:
            try:
                total_expected = int(response["total"])
                pbar.total = (total_expected + page_size - 1) // page_size
            except (TypeError, ValueError):
                pass
        if not batch:
            break
        rows.extend(batch)
        pbar.update(1)
        offset += page_size
        if total_expected is not None and len(rows) >= total_expected:
            break
        time.sleep(0.3)
    pbar.close()

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    df["period"] = pd.to_datetime(df["period"])
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df = df.rename(columns={"value": "demand_mwh", "period": "date"})
    # Safety net: collapse any residual (date, respondent, type) duplicates
    # from timezone fanout so downstream joins/aggregates aren't inflated.
    df = df.drop_duplicates(subset=["date", "respondent", "type"], keep="first")
    return df.sort_values(["respondent", "date"]).reset_index(drop=True)


def save(df: pd.DataFrame, out_dir: Path = RAW_EIA_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = out_dir / "eia930_daily_demand.parquet"
    csv_path = out_dir / "eia930_daily_demand.csv"
    df.to_parquet(parquet_path, index=False)
    df.to_csv(csv_path, index=False)
    return parquet_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2020-01-01")
    parser.add_argument("--end", default="2026-01-01")
    parser.add_argument("--api-key", default=None)
    parser.add_argument(
        "--timezone",
        default="Eastern",
        help="EIA timezone facet to pin (Eastern/Central/Mountain/Pacific/Arizona). "
        "Pass '' to disable and pull all 5 timezones (5x larger).",
    )
    args = parser.parse_args()

    df = fetch_demand(
        start=args.start,
        end=args.end,
        timezone=args.timezone or None,
        api_key=args.api_key,
    )
    if df.empty:
        print("No rows returned.")
        return
    path = save(df)
    print(f"Wrote {len(df):,} rows covering {df['respondent'].nunique()} regions to {path}")


if __name__ == "__main__":
    main()
