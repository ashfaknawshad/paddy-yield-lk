import numpy as np
import pandas as pd
import pytest

from src.compare_models import should_promote, unseen_rows
from src.features import LEAKY, TARGET, build_features, feature_columns
from src.monitor import psi, retrain_reasons
from src.utils import ROOT
from src.validate import validate_dataset

DATA = ROOT / "data" / "processed" / "paddy_yield_lk.csv"
MODEL = ROOT / "models" / "model.joblib"


def toy_history():
    rows = []
    for year in range(2015, 2021):
        for season, offset in (("Maha", 0), ("Yala", 1)):
            for scheme, base in (("major", 5000), ("minor", 4000)):
                rows.append({"cult_year": year, "season": season, "season_label": f"{year} {season}",
                             "season_order": year * 2 + offset, "district": "Kandy", "scheme": scheme,
                             "sown_ha": 1000.0, "harvested_ha": 990.0, TARGET: float(base + year)})
    return pd.DataFrame(rows)


def test_features_have_no_leaky_columns():
    f = build_features(toy_history())
    assert not set(feature_columns(f)) & set(LEAKY)


def test_lags_only_use_earlier_seasons():
    f = build_features(toy_history())
    row = f[(f["cult_year"] == 2020) & (f["season"] == "Yala") & (f["scheme"] == "major")].iloc[0]
    assert row["lag_prev_season"] == 5000 + 2020
    assert row["lag_same_season_1y"] == 5000 + 2019
    assert row["roll3_same_season"] == pytest.approx(5000 + (2019 + 2018 + 2017) / 3)


def test_future_row_gets_features_from_history_only():
    h = toy_history()
    future = h.iloc[[-1]].copy()
    future[["cult_year", "season", "season_order", TARGET]] = [2021, "Maha", 2021 * 2, np.nan]
    f = build_features(pd.concat([h, future], ignore_index=True))
    assert f.iloc[-1]["lag_same_season_1y"] == 4000 + 2020


def test_psi_detects_shift():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 1000)
    assert psi(ref, rng.normal(0, 1, 300)) < 0.1
    assert psi(ref, rng.normal(2, 1, 300)) > 0.25


def test_retrain_only_on_new_seasons_or_worse_error():
    assert retrain_reasons(0.8, 0) == []
    assert retrain_reasons(1.5, 0)
    assert retrain_reasons(0.8, 1)


def test_gate_scores_only_seasons_the_champion_never_saw():
    h = toy_history()
    new = unseen_rows(h, "2019 Yala")
    assert set(new["season_label"]) == {"2020 Maha", "2020 Yala"}
    assert unseen_rows(h, "2020 Yala").empty
    assert should_promote(500, 505)
    assert not should_promote(500, 520)


def test_validator_flags_bad_rows():
    bad = toy_history()
    bad.loc[0, TARGET] = 50
    assert any("avg_yield" in p for p in validate_dataset(bad))
    assert validate_dataset(toy_history()) == []


@pytest.mark.skipif(not DATA.exists(), reason="processed dataset not built")
def test_published_dataset_is_valid():
    assert validate_dataset(pd.read_csv(DATA)) == []


@pytest.mark.skipif(not MODEL.exists(), reason="model not trained")
def test_prediction_is_sane():
    from src.predict import predict

    p = predict("Anuradhapura", "major", "Maha", 2027, 55000, 0)
    assert 2000 < p.yield_kg_ha < 8000
    assert p.p10 <= p.yield_kg_ha <= p.p90
    assert len(p.drivers) > 5
