"""Walk-forward comparison of feature groups and of the ensemble against ridge.

Each cultivation year from 2013 to 2021 is predicted using only earlier years, so the final
test seasons (after 2021) are not used. Hyperparameters come from models/metadata.json. They
were tuned on 2019-2021, so treat those years as supporting rather than independent evidence.

Usage:
    python -m src.ablation
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.features import CATEGORICAL, TARGET, WEATHER, build_features, feature_columns
from src.train import fit_cat, fit_lgb, predict_cat, ridge_model
from src.utils import ROOT, load_config, project_path

YEARS = range(2013, 2022)
PAST_YIELDS = ["lag_prev_season", "lag_same_season_1y", "roll3_same_season", "district_prev_season",
               "national_prev_season"]


def main() -> None:
    cfg = load_config()
    seed = cfg["random_seed"]
    params = json.loads((ROOT / "models" / "metadata.json").read_text())["best_params"]
    df = build_features(pd.read_csv(project_path(cfg["paths"]["processed"]))).dropna(subset=[TARGET])
    base = feature_columns(df)
    variants = {
        "model features": base,
        "with fertiliser-ban flag": [*base, "fert_ban"],
        "without weather": [f for f in base if f not in WEATHER],
        "without past yields": [f for f in base if f not in PAST_YIELDS],
    }

    rows = []
    for name, feats in variants.items():
        numeric = [f for f in feats if f not in CATEGORICAL]
        for year in YEARS:
            tr, te = df[df["cult_year"] < year], df[df["cult_year"] == year]
            lgb = fit_lgb(params["lightgbm"], tr[feats], tr[TARGET], seed).predict(te[feats])
            cat = predict_cat(fit_cat(params["catboost"], tr[feats], tr[TARGET], seed), te[feats])
            ridge = ridge_model(numeric).fit(tr[feats], tr[TARGET]).predict(te[feats])
            y = te[TARGET].to_numpy()
            rows.append({"variant": name, "cult_year": year, "rows": len(te),
                         "ensemble_mae": np.mean(np.abs(y - (lgb + cat) / 2)),
                         "ridge_mae": np.mean(np.abs(y - ridge))})
    per_year = pd.DataFrame(rows)
    per_year.round(1).to_csv(ROOT / "reports" / "walkforward_by_year.csv", index=False)

    lines = ["# Walk-forward comparison", "",
             "Each year is predicted from earlier years only. MAE in kg/ha, pooled over rows.", ""]
    for label, years in (("2013-2021", YEARS), ("2013-2018 (before the tuning window)", range(2013, 2019))):
        lines += [f"## {label}", "", "| Features | Ensemble MAE | Ridge MAE | Years ensemble beats ridge |",
                  "|---|---|---|---|"]
        part = per_year[per_year["cult_year"].isin(years)]
        for name in variants:
            g = part[part["variant"] == name]
            ens = np.average(g["ensemble_mae"], weights=g["rows"])
            ridge = np.average(g["ridge_mae"], weights=g["rows"])
            wins = int((g["ensemble_mae"] < g["ridge_mae"]).sum())
            lines.append(f"| {name} | {ens:.1f} | {ridge:.1f} | {wins} of {len(g)} |")
        lines.append("")
    (ROOT / "reports" / "walkforward.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
