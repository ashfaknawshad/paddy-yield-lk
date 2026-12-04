"""Lightweight schema and range checks for the published dataset."""

from __future__ import annotations

import pandas as pd

from src.districts import DISTRICTS

REQUIRED = {
    "cult_year": "int",
    "season": "str",
    "season_order": "int",
    "district": "str",
    "scheme": "str",
    "sown_ha": "float",
    "harvested_ha": "float",
    "avg_yield_kg_ha": "float",
}


def validate_dataset(df: pd.DataFrame) -> list[str]:
    problems = []
    missing = [c for c in REQUIRED if c not in df]
    if missing:
        return [f"missing columns: {missing}"]
    if df[list(REQUIRED)].isna().any().any():
        problems.append("nulls in required columns")
    if not set(df["season"]).issubset({"Maha", "Yala"}):
        problems.append("unknown season values")
    if not set(df["scheme"]).issubset({"major", "minor", "rainfed"}):
        problems.append("unknown scheme values")
    unknown = set(df["district"]) - set(DISTRICTS)
    if unknown:
        problems.append(f"unknown districts: {sorted(unknown)}")
    if (df["sown_ha"] <= 0).any():
        problems.append("non-positive sown_ha")
    if (df["harvested_ha"] > df["sown_ha"] * 1.05 + 5).any():
        problems.append("harvested_ha exceeds sown_ha")
    if not df["avg_yield_kg_ha"].between(300, 9000).all():
        problems.append("avg_yield_kg_ha outside 300-9000")
    if df.duplicated(["season", "cult_year", "district", "scheme"]).any():
        problems.append("duplicate season-district-scheme rows")
    if "rain_mm" in df and (df["rain_mm"].dropna() < 0).any():
        problems.append("negative rainfall")
    return problems
