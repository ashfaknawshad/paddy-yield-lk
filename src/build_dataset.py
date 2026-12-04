"""Join DCS paddy statistics with seasonal weather into the published dataset.

Usage:
    python -m src.build_dataset
"""

from __future__ import annotations

import pandas as pd

from src.utils import load_config, project_path
from src.validate import validate_dataset

WEATHER_COLS = [
    "rain_mm", "rain_anomaly_pct", "rain_max_month_mm", "rain_min_month_mm",
    "t2m_mean", "t2m_max_mean", "t2m_min_mean", "rh2m_mean", "solar_mean",
]


def build(dcs: pd.DataFrame, weather: pd.DataFrame | None) -> pd.DataFrame:
    df = dcs.copy()
    if weather is not None:
        w = weather[["district", "season", "cult_year", *[c for c in WEATHER_COLS if c in weather]]]
        df = df.merge(w, on=["district", "season", "cult_year"], how="left")
    return df.sort_values(["season_order", "district", "scheme"]).reset_index(drop=True)


def main() -> None:
    cfg = load_config()
    dcs = pd.read_csv(project_path(cfg["paths"]["dcs_interim"]))
    weather_path = project_path(cfg["paths"]["weather_interim"])
    weather = pd.read_csv(weather_path) if weather_path.exists() else None
    if weather is None:
        print(f"warning: {weather_path} not found; building without weather (run python -m src.weather)")

    df = build(dcs, weather)
    problems = validate_dataset(df)
    if problems:
        for p in problems:
            print(f"VALIDATION: {p}")
        raise SystemExit("dataset failed validation")

    out = project_path(cfg["paths"]["processed"])
    df.to_csv(out, index=False)
    seasons = df[["season", "cult_year"]].drop_duplicates().shape[0]
    print(f"{len(df)} rows, {seasons} seasons, {df['district'].nunique()} districts -> {out}")
    if weather is not None:
        print(f"rows without weather: {df['rain_mm'].isna().sum()}")


if __name__ == "__main__":
    main()
