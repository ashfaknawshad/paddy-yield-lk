"""Fetch monthly NASA POWER weather for each district and aggregate it to paddy seasons.

Maha (cult_year Y) = Oct-Dec of Y-1 and Jan-Mar of Y.
Yala (cult_year Y) = Apr-Sep of Y.

Usage:
    python -m src.weather
"""

from __future__ import annotations

import calendar
import json
import socket
import time

import pandas as pd
import requests
import urllib3.util.connection

from src.districts import DISTRICTS
from src.utils import load_config, project_path

MISSING = -999.0

# Some networks advertise IPv6 but cannot reach NASA POWER over it, so each request
# stalls for minutes before falling back. Resolve IPv4 addresses only.
urllib3.util.connection.allowed_gai_family = lambda: socket.AF_INET


def fetch_district(api_url: str, params: list[str], lat: float, lon: float, start: int, end: int) -> dict:
    query = {
        "parameters": ",".join(params),
        "community": "AG",
        "latitude": lat,
        "longitude": lon,
        "start": start,
        "end": end,
        "format": "JSON",
    }
    for attempt in range(4):
        try:
            r = requests.get(api_url, params=query, timeout=120)
            r.raise_for_status()
            return r.json()
        except requests.RequestException as exc:
            if attempt == 3:
                raise
            wait = 5 * (attempt + 1)
            print(f"  retry in {wait}s ({exc})")
            time.sleep(wait)
    raise RuntimeError("unreachable")


def to_monthly_frame(district: str, payload: dict) -> pd.DataFrame:
    values = payload["properties"]["parameter"]
    units = {k: v.get("units", "") for k, v in payload.get("parameters", {}).items()}
    records = {}
    for param, series in values.items():
        for key, val in series.items():
            year, month = int(key[:4]), int(key[4:])
            if month == 13:
                continue
            records.setdefault((year, month), {})[param] = None if val == MISSING else val
    df = pd.DataFrame([{"year": y, "month": m, **v} for (y, m), v in records.items()])
    df.insert(0, "district", district)
    if "PRECTOTCORR" in df and units.get("PRECTOTCORR", "mm/day").lower().startswith("mm/day"):
        days = [calendar.monthrange(y, m)[1] for y, m in zip(df["year"], df["month"])]
        df["rain_mm"] = df["PRECTOTCORR"] * days
    elif "PRECTOTCORR" in df:
        df["rain_mm"] = df["PRECTOTCORR"]
    return df


def to_seasonal(monthly: pd.DataFrame, maha: list[int], yala: list[int]) -> pd.DataFrame:
    m = monthly.copy()
    m["season"] = m["month"].map(lambda x: "Maha" if x in maha else ("Yala" if x in yala else None))
    m["cult_year"] = m["year"] + ((m["season"] == "Maha") & (m["month"] >= 10)).astype(int)
    agg = m.groupby(["district", "season", "cult_year"]).agg(
        n_months=("rain_mm", "count"),
        rain_mm=("rain_mm", "sum"),
        rain_max_month_mm=("rain_mm", "max"),
        rain_min_month_mm=("rain_mm", "min"),
        t2m_mean=("T2M", "mean"),
        t2m_max_mean=("T2M_MAX", "mean"),
        t2m_min_mean=("T2M_MIN", "mean"),
        rh2m_mean=("RH2M", "mean"),
        solar_mean=("ALLSKY_SFC_SW_DWN", "mean"),
    ).reset_index()
    agg = agg[agg["n_months"] == 6].drop(columns="n_months")
    clim = agg.groupby(["district", "season"])["rain_mm"].transform("mean")
    agg["rain_anomaly_pct"] = ((agg["rain_mm"] - clim) / clim * 100).round(1)
    return agg.round(2)


def main() -> None:
    cfg = load_config()
    w = cfg["weather"]
    cache_dir = project_path("data/raw/weather/x").parent
    frames = []
    for district, (lat, lon) in DISTRICTS.items():
        cache = cache_dir / f"{district.replace(' ', '_')}.json"
        if cache.exists():
            payload = json.loads(cache.read_text())
        else:
            print(f"fetching {district}")
            payload = fetch_district(w["api_url"], w["parameters"], lat, lon, w["start_year"], w["end_year"])
            cache.write_text(json.dumps(payload))
            time.sleep(1)
        frames.append(to_monthly_frame(district, payload))

    monthly = pd.concat(frames, ignore_index=True)
    monthly.to_csv(project_path("data/interim/weather_monthly.csv"), index=False)
    seasonal = to_seasonal(monthly, cfg["seasons"]["maha_months"], cfg["seasons"]["yala_months"])
    out = project_path(cfg["paths"]["weather_interim"])
    seasonal.to_csv(out, index=False)
    print(f"{len(seasonal)} district-season rows -> {out}")


if __name__ == "__main__":
    main()
