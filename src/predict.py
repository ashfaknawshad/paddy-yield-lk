"""Inference helpers shared by the Streamlit app, the API and the tests."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import Pool

from src.features import CATEGORICAL, TARGET, WEATHER, build_features
from src.utils import ROOT, Season

MODEL_PATH = ROOT / "models" / "model.joblib"
DATA_PATH = ROOT / "data" / "processed" / "paddy_yield_lk.csv"


@dataclass
class Prediction:
    yield_kg_ha: float
    p10: float
    p90: float
    production_t: float
    drivers: pd.Series
    features: pd.Series


@lru_cache(maxsize=1)
def load_bundle(path: Path = MODEL_PATH) -> dict:
    return joblib.load(path)


@lru_cache(maxsize=1)
def load_history(path: Path = DATA_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def _weather_for(history: pd.DataFrame, district: str, season: str, rain_anomaly_pct: float) -> dict:
    cols = [c for c in WEATHER if c in history.columns]
    if not cols:
        return {}
    clim = history[(history["district"] == district) & (history["season"] == season)][cols].mean(numeric_only=True)
    out = clim.to_dict()
    if "rain_mm" in out and pd.notna(out["rain_mm"]):
        out["rain_mm"] = out["rain_mm"] * (1 + rain_anomaly_pct / 100)
    if "rain_anomaly_pct" in out:
        out["rain_anomaly_pct"] = rain_anomaly_pct
    return out


def make_query_row(history: pd.DataFrame, district: str, scheme: str, season: str, cult_year: int,
                   sown_ha: float, rain_anomaly_pct: float = 0.0) -> pd.DataFrame:
    s = Season(season, int(cult_year))
    row = {"cult_year": s.cult_year, "season": s.name, "season_label": s.label, "season_order": s.order,
           "district": district, "scheme": scheme, "sown_ha": float(sown_ha), TARGET: np.nan,
           **_weather_for(history, district, season, rain_anomaly_pct)}
    return pd.DataFrame([row])


def _features_for(history: pd.DataFrame, query: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    meta = bundle["meta"]
    key = ["district", "scheme", "season_order"]
    hist = history.merge(query[key], on=key, how="left", indicator=True)
    hist = hist[hist["_merge"] == "left_only"].drop(columns="_merge")
    full = build_features(pd.concat([hist, query], ignore_index=True))
    X = full.iloc[[-1]][meta["features"]].copy()
    for c in CATEGORICAL:
        X[c] = pd.Categorical(X[c].astype(str), categories=bundle["categories"][c])
    return X


def _catboost_frame(X: pd.DataFrame) -> pd.DataFrame:
    Xc = X.copy()
    for c in CATEGORICAL:
        Xc[c] = Xc[c].astype(str)
    return Xc


def predict(district: str, scheme: str, season: str, cult_year: int, sown_ha: float,
            rain_anomaly_pct: float = 0.0, bundle: dict | None = None,
            history: pd.DataFrame | None = None) -> Prediction:
    bundle = bundle or load_bundle()
    history = load_history() if history is None else history
    query = make_query_row(history, district, scheme, season, cult_year, sown_ha, rain_anomaly_pct)
    X = _features_for(history, query, bundle)

    models = bundle["models"]
    selected = bundle["meta"]["selected_model"]
    lgb_pred = float(models["lightgbm"].predict(X)[0])
    lgb_contrib = models["lightgbm"].predict(X, pred_contrib=True)[0][:-1]
    if selected == "lightgbm" or models.get("catboost") is None:
        point, contrib = lgb_pred, lgb_contrib
    else:
        Xc = _catboost_frame(X)
        cat_pred = float(models["catboost"].predict(Xc)[0])
        cat_contrib = models["catboost"].get_feature_importance(
            Pool(Xc, cat_features=CATEGORICAL), type="ShapValues")[0][:-1]
        if selected == "catboost":
            point, contrib = cat_pred, cat_contrib
        else:
            point, contrib = (lgb_pred + cat_pred) / 2, (lgb_contrib + cat_contrib) / 2

    margin = bundle.get("conformal_margin", 0.0)
    lo = min(float(models["q_lo"].predict(X)[0]) - margin, point)
    hi = max(float(models["q_hi"].predict(X)[0]) + margin, point)
    drivers = pd.Series(contrib, index=bundle["meta"]["features"]).sort_values(key=np.abs, ascending=False)
    return Prediction(
        yield_kg_ha=point, p10=max(lo, 0.0), p90=hi,
        production_t=point * float(sown_ha) / 1000,
        drivers=drivers, features=X.iloc[0],
    )
