"""Train, tune and evaluate the yield models.

Split by time (never at random):
    train : cult_year <= split.train_end_cult_year
    valid : up to split.valid_end_cult_year (model selection and tuning)
    test  : later seasons (reported once, at the end)

Models:
    baseline_naive  : same district, scheme and season last year (fallback: previous season)
    baseline_ridge  : ridge regression on one-hot categories and imputed numeric features
    lightgbm        : tuned with Optuna on the validation seasons
    catboost        : tuned with Optuna on the validation seasons
    ensemble        : mean of LightGBM and CatBoost (kept only if it wins on validation)

The winner is refit on train + valid and scored on test. LightGBM quantile models
(10th and 90th percentile) give the prediction interval shown in the app.

Usage:
    python -m src.train [--trials 40]
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone

import joblib
import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features import CATEGORICAL, TARGET, build_features, feature_columns
from src.utils import ROOT, load_config, project_path

optuna.logging.set_verbosity(optuna.logging.WARNING)


def metrics(y: np.ndarray, p: np.ndarray, w: np.ndarray | None = None) -> dict:
    out = {
        "MAE": float(mean_absolute_error(y, p)),
        "RMSE": float(np.sqrt(mean_squared_error(y, p))),
        "MAPE_pct": float(np.mean(np.abs((y - p) / y)) * 100),
        "R2": float(r2_score(y, p)),
    }
    if w is not None:
        out["area_weighted_MAE"] = float(np.average(np.abs(y - p), weights=w))
    return {k: round(v, 4) for k, v in out.items()}


def naive_predict(df: pd.DataFrame) -> np.ndarray:
    return (df["lag_same_season_1y"].fillna(df["lag_prev_season"]).fillna(df["district_prev_season"])
            .fillna(df["national_prev_season"]).to_numpy())


def ridge_model(numeric: list[str]):
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
    ])
    return make_pipeline(pre, Ridge(alpha=1.0))


def lgb_params(trial: optuna.Trial) -> dict:
    return {
        "n_estimators": trial.suggest_int("n_estimators", 200, 1500, step=100),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 8, 64, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 60),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "subsample_freq": 1,
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
    }


def cat_params(trial: optuna.Trial) -> dict:
    return {
        "iterations": trial.suggest_int("iterations", 300, 1500, step=100),
        "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
        "depth": trial.suggest_int("depth", 4, 8),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1, 20, log=True),
    }


def fit_lgb(params: dict, X: pd.DataFrame, y: pd.Series, seed: int, **extra) -> lgb.LGBMRegressor:
    m = lgb.LGBMRegressor(**params, **extra, random_state=seed, verbose=-1)
    return m.fit(X, y, categorical_feature=CATEGORICAL)


def fit_cat(params: dict, X: pd.DataFrame, y: pd.Series, seed: int) -> CatBoostRegressor:
    m = CatBoostRegressor(**params, loss_function="MAE", random_seed=seed, verbose=False,
                          allow_writing_files=False)
    Xc = X.copy()
    for c in CATEGORICAL:
        Xc[c] = Xc[c].astype(str)
    return m.fit(Xc, y, cat_features=CATEGORICAL)


def predict_cat(m: CatBoostRegressor, X: pd.DataFrame) -> np.ndarray:
    Xc = X.copy()
    for c in CATEGORICAL:
        Xc[c] = Xc[c].astype(str)
    return m.predict(Xc)


def tune(name: str, space, fit, predict, Xtr, ytr, Xva, yva, trials: int, seed: int) -> dict:
    def objective(trial):
        model = fit(space(trial), Xtr, ytr, seed)
        return mean_absolute_error(yva, predict(model, Xva))

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=trials, show_progress_bar=False)
    print(f"{name}: best valid MAE {study.best_value:.1f} after {trials} trials")
    return study.best_params


def data_hash(df: pd.DataFrame) -> str:
    return hashlib.sha256(pd.util.hash_pandas_object(df, index=False).values.tobytes()).hexdigest()[:12]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=40)
    args = ap.parse_args()
    cfg = load_config()
    seed = cfg["random_seed"]
    split = cfg["split"]

    raw = pd.read_csv(project_path(cfg["paths"]["processed"]))
    df = build_features(raw)
    feats = feature_columns(df)
    numeric = [c for c in feats if c not in CATEGORICAL]
    df = df.dropna(subset=[TARGET])

    tr = df[df["cult_year"] <= split["train_end_cult_year"]]
    va = df[(df["cult_year"] > split["train_end_cult_year"]) & (df["cult_year"] <= split["valid_end_cult_year"])]
    te = df[df["cult_year"] > split["valid_end_cult_year"]]
    trva = pd.concat([tr, va])
    print(f"train {len(tr)} | valid {len(va)} | test {len(te)} rows")

    def X(d):
        return d[feats]

    results: dict[str, dict] = {}
    valid_preds: dict[str, np.ndarray] = {}

    valid_preds["baseline_naive"] = naive_predict(va)
    ridge = ridge_model(numeric).fit(X(tr), tr[TARGET])
    valid_preds["baseline_ridge"] = ridge.predict(X(va))

    best_lgb = tune("lightgbm", lgb_params, fit_lgb, lambda m, x: m.predict(x),
                    X(tr), tr[TARGET], X(va), va[TARGET], args.trials, seed)
    best_lgb.update({"subsample_freq": 1})
    best_cat = tune("catboost", cat_params, fit_cat, predict_cat,
                    X(tr), tr[TARGET], X(va), va[TARGET], max(10, args.trials // 3), seed)
    lgb_va = fit_lgb(best_lgb, X(tr), tr[TARGET], seed).predict(X(va))
    cat_va = predict_cat(fit_cat(best_cat, X(tr), tr[TARGET], seed), X(va))
    valid_preds["lightgbm"] = lgb_va
    valid_preds["catboost"] = cat_va
    valid_preds["ensemble"] = (lgb_va + cat_va) / 2

    for name, p in valid_preds.items():
        results.setdefault(name, {})["valid"] = metrics(va[TARGET].to_numpy(), p, va["sown_ha"].to_numpy())

    candidates = ["lightgbm", "catboost", "ensemble"]
    winner = min(candidates, key=lambda n: results[n]["valid"]["MAE"])
    print(f"selected on validation: {winner}")

    final_lgb = fit_lgb(best_lgb, X(trva), trva[TARGET], seed)
    final_cat = fit_cat(best_cat, X(trva), trva[TARGET], seed)
    test_preds = {
        "baseline_naive": naive_predict(te),
        "baseline_ridge": ridge_model(numeric).fit(X(trva), trva[TARGET]).predict(X(te)),
        "lightgbm": final_lgb.predict(X(te)),
        "catboost": predict_cat(final_cat, X(te)),
    }
    test_preds["ensemble"] = (test_preds["lightgbm"] + test_preds["catboost"]) / 2
    for name, p in test_preds.items():
        results[name]["test"] = metrics(te[TARGET].to_numpy(), p, te["sown_ha"].to_numpy())

    q_params = dict(best_lgb)
    va_lo = fit_lgb(q_params, X(tr), tr[TARGET], seed, objective="quantile", alpha=0.1).predict(X(va))
    va_hi = fit_lgb(q_params, X(tr), tr[TARGET], seed, objective="quantile", alpha=0.9).predict(X(va))
    scores = np.maximum(va_lo - va[TARGET].to_numpy(), va[TARGET].to_numpy() - va_hi)
    n = len(scores)
    cqr_margin = float(np.quantile(scores, min(1.0, np.ceil((n + 1) * 0.8) / n)))

    q_lo = fit_lgb(q_params, X(trva), trva[TARGET], seed, objective="quantile", alpha=0.1)
    q_hi = fit_lgb(q_params, X(trva), trva[TARGET], seed, objective="quantile", alpha=0.9)
    point = test_preds[winner]
    lo = np.minimum(q_lo.predict(X(te)) - cqr_margin, point)
    hi = np.maximum(q_hi.predict(X(te)) + cqr_margin, point)
    coverage = float(np.mean((te[TARGET] >= lo) & (te[TARGET] <= hi)))
    width = float(np.mean(hi - lo))

    shock = te["fert_ban"].astype(int) == 1
    for name, p in test_preds.items():
        results[name]["test_excl_fert_ban"] = metrics(te[TARGET].to_numpy()[~shock], p[~shock],
                                                      te["sown_ha"].to_numpy()[~shock])
    coverage_excl = float(np.mean(((te[TARGET] >= lo) & (te[TARGET] <= hi))[~shock]))

    print("\n             valid MAE   test MAE   test MAPE%  test R2   test MAE excl. 2021/22 ban")
    for name in results:
        v, t, x = results[name]["valid"], results[name]["test"], results[name]["test_excl_fert_ban"]
        print(f"{name:14s} {v['MAE']:9.1f} {t['MAE']:10.1f} {t['MAPE_pct']:10.2f} {t['R2']:8.3f} {x['MAE']:12.1f}")
    print(f"80% interval (conformalised, margin {cqr_margin:.0f}): test coverage {coverage:.1%}, "
          f"excl. ban season {coverage_excl:.1%}, mean width {width:.0f} kg/ha")

    err = te.assign(abs_err=np.abs(te[TARGET] - point), naive_err=np.abs(te[TARGET] - test_preds["baseline_naive"]))
    per_season = err.groupby("season_label", sort=False)[["abs_err", "naive_err"]].mean().round(1)

    imp = pd.Series(final_lgb.booster_.feature_importance("gain"), index=feats).sort_values(ascending=False)

    model_dir = ROOT / "models"
    reports = ROOT / "reports"
    model_dir.mkdir(exist_ok=True)
    reports.mkdir(exist_ok=True)
    version = datetime.now(timezone.utc).strftime("%Y%m%d%H%M")
    meta = {
        "model_version": version,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "selected_model": winner,
        "features": feats,
        "categorical": CATEGORICAL,
        "target": TARGET,
        "split": split,
        "rows": {"train": len(tr), "valid": len(va), "test": len(te)},
        "data_sha256_12": data_hash(raw),
        "last_season_in_data": raw.sort_values("season_order")["season_label"].iloc[-1],
        "best_params": {"lightgbm": best_lgb, "catboost": best_cat},
        "metrics": results,
        "interval": {"level": 0.8, "method": "LightGBM quantile (p10, p90) + split-conformal margin from valid",
                     "conformal_margin": round(cqr_margin, 1), "test_coverage": round(coverage, 4),
                     "test_coverage_excl_fert_ban": round(coverage_excl, 4), "test_mean_width": round(width, 1)},
        "test_mae_by_season": per_season.reset_index().to_dict(orient="records"),
    }

    production = {
        "lightgbm": fit_lgb(best_lgb, X(df), df[TARGET], seed),
        "catboost": fit_cat(best_cat, X(df), df[TARGET], seed) if winner != "lightgbm" else None,
        "q_lo": fit_lgb(q_params, X(df), df[TARGET], seed, objective="quantile", alpha=0.1),
        "q_hi": fit_lgb(q_params, X(df), df[TARGET], seed, objective="quantile", alpha=0.9),
    }
    categories = {c: list(df[c].cat.categories) for c in CATEGORICAL}
    joblib.dump({"models": production, "meta": meta, "categories": categories, "conformal_margin": cqr_margin},
                model_dir / "model.joblib")
    (model_dir / "metadata.json").write_text(json.dumps(meta, indent=2))
    (reports / "metrics.json").write_text(json.dumps({"metrics": results, "interval": meta["interval"]}, indent=2))
    imp.round(1).to_csv(reports / "feature_importance.csv", header=["gain"])
    pd.DataFrame({
        "season_label": te["season_label"], "district": te["district"], "scheme": te["scheme"],
        "actual": te[TARGET], "predicted": np.round(point), "p10": np.round(lo), "p90": np.round(hi),
        "naive": test_preds["baseline_naive"],
    }).to_csv(reports / "test_predictions.csv", index=False)
    print(f"\nsaved models/model.joblib (version {version}) and reports/")

    try:
        import mlflow

        mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
        mlflow.set_experiment("paddy-yield-lk")
        with mlflow.start_run(run_name=f"{winner}-{version}"):
            mlflow.log_params({f"lgb_{k}": v for k, v in best_lgb.items()})
            mlflow.log_params({f"cat_{k}": v for k, v in best_cat.items()})
            mlflow.log_params({"selected_model": winner, "trials": args.trials, "data_hash": meta["data_sha256_12"]})
            for name, r in results.items():
                for part, m in r.items():
                    mlflow.log_metrics({f"{part}_{name}_{k}": v for k, v in m.items()})
            mlflow.log_metrics({"test_interval_coverage": coverage})
            mlflow.log_artifacts(str(reports))
        print("logged run to MLflow (mlflow.db); view with: mlflow ui --backend-store-uri sqlite:///mlflow.db")
    except Exception as exc:  # noqa: BLE001
        print(f"MLflow logging skipped: {exc}")


if __name__ == "__main__":
    main()
