"""Model features. Only information available before harvest is used.

Not used as inputs (known only after harvest, so they would leak the target):
harvested_ha, nett harvested extent and production.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TARGET = "avg_yield_kg_ha"
KEYS = ["district", "scheme"]
CATEGORICAL = ["district", "scheme", "season"]
WEATHER = ["rain_mm", "rain_anomaly_pct", "rain_max_month_mm", "rain_min_month_mm",
           "t2m_mean", "t2m_max_mean", "t2m_min_mean", "rh2m_mean", "solar_mean"]
NUMERIC_BASE = [
    "cult_year", "sown_ha", "log_sown_ha", "scheme_share", "sown_change_same_season",
    "lag_prev_season", "lag_same_season_1y", "roll3_same_season", "district_prev_season",
    "national_prev_season",
]
LEAKY = ["harvested_ha", "production_mt", "nett_harv_all", "harv_all"]


def _weighted_yield(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    g = df.dropna(subset=[TARGET]).assign(w=lambda d: d[TARGET] * d["sown_ha"])
    out = g.groupby(by, as_index=False)[["w", "sown_ha"]].sum()
    out["value"] = out["w"] / out["sown_ha"]
    return out.drop(columns=["w", "sown_ha"])


def _lag(df: pd.DataFrame, offset: int, name: str) -> pd.Series:
    src = df[[*KEYS, "season_order", TARGET]].dropna(subset=[TARGET]).copy()
    src["season_order"] = src["season_order"] + offset
    merged = df[[*KEYS, "season_order"]].merge(src.rename(columns={TARGET: name}), on=[*KEYS, "season_order"],
                                               how="left")
    return merged[name].to_numpy()


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add feature columns. Rows with a missing target (future seasons) get features from history only."""
    out = df.copy().reset_index(drop=True)
    out["log_sown_ha"] = np.log1p(out["sown_ha"])
    district_sown = out.groupby(["district", "season_order"])["sown_ha"].transform("sum")
    out["scheme_share"] = out["sown_ha"] / district_sown

    out["lag_prev_season"] = _lag(out, 1, "lag_prev_season")
    out["lag_same_season_1y"] = _lag(out, 2, "lag_same_season_1y")
    lags = np.column_stack([_lag(out, k, f"l{k}") for k in (2, 4, 6)])
    counts = (~np.isnan(lags)).sum(axis=1)
    sums = np.nansum(lags, axis=1)
    out["roll3_same_season"] = np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)

    prev_sown = out[[*KEYS, "season_order", "sown_ha"]].copy()
    prev_sown["season_order"] += 2
    out = out.merge(prev_sown.rename(columns={"sown_ha": "_sown_1y"}), on=[*KEYS, "season_order"], how="left")
    out["sown_change_same_season"] = out["sown_ha"] / out["_sown_1y"] - 1
    out = out.drop(columns="_sown_1y")

    dist = _weighted_yield(out, ["district", "season_order"]).rename(columns={"value": "district_prev_season"})
    dist["season_order"] += 1
    out = out.merge(dist, on=["district", "season_order"], how="left")
    nat = _weighted_yield(out, ["season_order"]).rename(columns={"value": "national_prev_season"})
    nat["season_order"] += 1
    out = out.merge(nat, on=["season_order"], how="left")

    # Marker for reporting results with and without the shock. Not a model input: it is zero in all
    # training years and removing it did not change walk-forward error (see src/ablation.py).
    out["fert_ban"] = (((out["season"] == "Yala") & (out["cult_year"] == 2021))
                       | ((out["season"] == "Maha") & (out["cult_year"] == 2022))).astype(int)
    for c in CATEGORICAL:
        out[c] = out[c].astype("category")
    return out


def feature_columns(df: pd.DataFrame) -> list[str]:
    cols = CATEGORICAL + NUMERIC_BASE + [c for c in WEATHER if c in df.columns]
    assert not set(cols) & set(LEAKY), "leaky column in features"
    return cols
