"""Data drift and performance monitoring, light enough to run in GitHub Actions.

Compares the newest season in the dataset with the data the model was trained on:
  * data drift   : Population Stability Index (PSI) for each numeric feature
  * label check  : if seasons newer than the model exist, the model's MAE on them
                   (otherwise the newest test season from training) vs the test MAE

Writes reports/drift_report.json and reports/drift_report.md.
Retraining is recommended when the model's error on the newest labelled season is more
than 1.3x its test error, when new seasons have arrived since training, or when more
than a third of the features show large drift (PSI > 0.25). Features that take one value
per season (year, national yield, fertiliser-ban flag) are left out of PSI.
Exit code 1 with --fail-on-retrain when retraining is recommended, so a workflow can react.

Usage:
    python -m src.monitor [--fail-on-retrain]
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.features import CATEGORICAL, TARGET, build_features
from src.predict import load_bundle
from src.utils import ROOT, load_config, project_path

PSI_MODERATE, PSI_LARGE, MAE_RATIO_LIMIT = 0.1, 0.25, 1.3


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    reference, current = reference[~np.isnan(reference)], current[~np.isnan(current)]
    if len(reference) < 20 or len(current) < 5:
        return float("nan")
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    ref = np.histogram(reference, edges)[0] / len(reference)
    cur = np.histogram(current, edges)[0] / len(current)
    ref, cur = np.clip(ref, 1e-4, None), np.clip(cur, 1e-4, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fail-on-retrain", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    bundle = load_bundle()
    meta = bundle["meta"]

    df = build_features(pd.read_csv(project_path(cfg["paths"]["processed"]))).dropna(subset=[TARGET])
    newest = df["season_order"].max()
    current = df[df["season_order"] == newest]
    reference = df[df["season_order"] < newest]
    current_label = current["season_label"].iloc[0]

    season_constant = {"cult_year", "national_prev_season", "fert_ban"}
    numeric = [f for f in meta["features"] if f not in CATEGORICAL and f not in season_constant]
    rows = []
    for f in numeric:
        v = psi(reference[f].to_numpy(float), current[f].to_numpy(float))
        level = "n/a" if np.isnan(v) else ("large" if v > PSI_LARGE else "moderate" if v > PSI_MODERATE else "stable")
        rows.append({"feature": f, "psi": None if np.isnan(v) else round(v, 3), "level": level})
    rows.sort(key=lambda r: -(r["psi"] or 0))

    trained_upto = meta["last_season_in_data"]
    seasons_after_training = df[df["season_order"] > df.loc[df["season_label"] == trained_upto, "season_order"].max()]

    perf = None
    ref_mae = meta["metrics"][meta["selected_model"]]["test"]["MAE"]
    if len(seasons_after_training):
        from src.predict import _catboost_frame

        X = seasons_after_training[meta["features"]].copy()
        for c in CATEGORICAL:
            X[c] = pd.Categorical(X[c].astype(str), categories=bundle["categories"][c])
        models = bundle["models"]
        if meta["selected_model"] == "catboost" and models.get("catboost") is not None:
            p = models["catboost"].predict(_catboost_frame(X))
        else:
            p = models["lightgbm"].predict(X)
        cur_mae = float(np.mean(np.abs(seasons_after_training[TARGET].to_numpy() - p)))
        perf = {"source": "seasons newer than the model",
                "seasons": sorted(set(seasons_after_training["season_label"]))}
    else:
        tp = pd.read_csv(ROOT / "reports" / "test_predictions.csv")
        last = tp[tp["season_label"] == tp["season_label"].iloc[-1]]
        cur_mae = float(np.mean(np.abs(last["actual"] - last["predicted"])))
        perf = {"source": "newest test season from training", "seasons": [last["season_label"].iloc[0]]}
    perf.update({"current_mae": round(cur_mae, 1), "reference_mae": ref_mae, "ratio": round(cur_mae / ref_mae, 3)})

    large = [r["feature"] for r in rows if r["level"] == "large"]
    reasons = []
    if len(large) > len(rows) / 3:
        reasons.append(f"large drift in {len(large)} of {len(rows)} features: {', '.join(large)}")
    if perf["ratio"] > MAE_RATIO_LIMIT:
        reasons.append(f"MAE ratio {perf['ratio']} > {MAE_RATIO_LIMIT}")
    if len(seasons_after_training):
        reasons.append(f"{len(set(seasons_after_training['season_label']))} new season(s) since training")
    status = "retrain recommended" if reasons else "ok"

    report = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model_version": meta["model_version"],
        "current_season": current_label,
        "status": status,
        "reasons": reasons,
        "performance": perf,
        "features": rows,
        "thresholds": {"psi_moderate": PSI_MODERATE, "psi_large": PSI_LARGE, "mae_ratio": MAE_RATIO_LIMIT},
    }
    out = ROOT / "reports"
    out.mkdir(exist_ok=True)
    (out / "drift_report.json").write_text(json.dumps(report, indent=2))
    lines = [f"# Drift report: {current_label}", "", f"- Checked: {report['checked_at_utc']}",
             f"- Model version: {meta['model_version']}", f"- **Status: {status}**"]
    lines += [f"  - {r}" for r in reasons]
    lines += ["", f"MAE on {', '.join(perf['seasons'])}: {perf['current_mae']} kg/ha "
              f"(test MAE {perf['reference_mae']}, ratio {perf['ratio']})", "", "| feature | PSI | level |",
              "|---|---|---|"]
    lines += [f"| {r['feature']} | {r['psi']} | {r['level']} |" for r in rows]
    (out / "drift_report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:8]))
    if args.fail_on_retrain and status != "ok":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
