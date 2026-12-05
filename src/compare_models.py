"""Champion vs challenger gate used by the retraining workflow.

Both models are scored on the same rows: the seasons that are newer than anything the
champion was trained on. The challenger is refit with its own settings on the seasons the
champion saw, so neither model has seen the rows used to judge them. The challenger is
promoted only if its error there is no worse than the champion's, within 2%. With no unseen
season there is nothing fair to compare on, so the champion is kept.

Usage:
    python -m src.compare_models champion.joblib challenger.joblib

Prints the decision and, inside GitHub Actions, sets the step output `promote`.
"""

from __future__ import annotations

import os
import sys

import joblib
import numpy as np
import pandas as pd

from src.features import CATEGORICAL, TARGET, build_features
from src.train import fit_cat, fit_lgb, predict_cat
from src.utils import load_config, project_path

TOLERANCE = 1.02


def unseen_rows(df: pd.DataFrame, champion_last_season: str) -> pd.DataFrame:
    """Rows from seasons after the newest season the champion was trained on."""
    last = df.loc[df["season_label"] == champion_last_season, "season_order"]
    if last.empty:
        raise ValueError(f"champion's last season {champion_last_season!r} is not in the dataset")
    return df[df["season_order"] > last.max()]


def should_promote(champion_mae: float, challenger_mae: float) -> bool:
    return challenger_mae <= champion_mae * TOLERANCE


def _combine(selected: str, lgb_pred, cat_pred):
    """Point prediction of the selected model type; the arguments are called only when needed."""
    if selected == "lightgbm":
        return lgb_pred()
    if selected == "catboost":
        return cat_pred()
    return (lgb_pred() + cat_pred()) / 2


def champion_predict(bundle: dict, rows: pd.DataFrame) -> np.ndarray:
    meta, models = bundle["meta"], bundle["models"]
    X = rows[meta["features"]].copy()
    for c in CATEGORICAL:
        X[c] = pd.Categorical(X[c].astype(str), categories=bundle["categories"][c])
    return _combine(meta["selected_model"], lambda: models["lightgbm"].predict(X),
                    lambda: predict_cat(models["catboost"], X))


def challenger_predict(meta: dict, history: pd.DataFrame, rows: pd.DataFrame, seed: int) -> np.ndarray:
    feats, params = meta["features"], meta["best_params"]
    X, y = history[feats], history[TARGET]
    return _combine(meta["selected_model"],
                    lambda: fit_lgb(params["lightgbm"], X, y, seed).predict(rows[feats]),
                    lambda: predict_cat(fit_cat(params["catboost"], X, y, seed), rows[feats]))


def main() -> None:
    cfg = load_config()
    champion, challenger = joblib.load(sys.argv[1]), joblib.load(sys.argv[2])
    df = build_features(pd.read_csv(project_path(cfg["paths"]["processed"]))).dropna(subset=[TARGET])
    new = unseen_rows(df, champion["meta"]["last_season_in_data"])

    lines = ["## Champion vs challenger", ""]
    if new.empty:
        promote = False
        lines.append("No season newer than the champion's training data, so there is no fair comparison.")
    else:
        history = df[df["season_order"] < new["season_order"].min()]
        y = new[TARGET].to_numpy()
        old = float(np.mean(np.abs(y - champion_predict(champion, new))))
        cand = float(np.mean(np.abs(y - challenger_predict(challenger["meta"], history, new, cfg["random_seed"]))))
        promote = should_promote(old, cand)
        seasons = ", ".join(new.sort_values("season_order")["season_label"].unique())
        lines += [f"Scored on {len(new)} rows that neither model was trained on: {seasons}.", "",
                  "| Model | Version | Type | MAE (kg/ha) |", "|---|---|---|---|"]
        for role, bundle, mae in (("champion", champion, old), ("challenger", challenger, cand)):
            m = bundle["meta"]
            lines.append(f"| {role} | {m['model_version']} | {m['selected_model']} | {mae:.1f} |")
    lines += ["", f"**Decision: {'promote challenger' if promote else 'keep champion'}**"]
    print("\n".join(lines))
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as f:
            f.write(f"promote={'true' if promote else 'false'}\n")


if __name__ == "__main__":
    main()
