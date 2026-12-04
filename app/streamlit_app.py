import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import altair as alt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src.predict import load_bundle, load_history, predict  # noqa: E402
from src.utils import Season  # noqa: E402

st.set_page_config(page_title="Paddy Yield LK", page_icon="🌾", layout="wide")

FEATURE_LABELS = {
    "lag_prev_season": "Yield last season",
    "lag_same_season_1y": "Yield same season last year",
    "roll3_same_season": "3-year average (same season)",
    "district_prev_season": "District yield last season",
    "national_prev_season": "National yield last season",
    "sown_ha": "Sown extent",
    "log_sown_ha": "Sown extent (log)",
    "scheme_share": "Share of district area in this scheme",
    "sown_change_same_season": "Change in sown extent vs last year",
    "cult_year": "Year (long-term trend)",
    "fert_ban": "2021/22 fertiliser ban",
    "rain_mm": "Seasonal rainfall",
    "rain_anomaly_pct": "Rainfall vs normal",
    "rain_max_month_mm": "Wettest month rainfall",
    "rain_min_month_mm": "Driest month rainfall",
    "t2m_mean": "Mean temperature",
    "t2m_max_mean": "Max temperature",
    "t2m_min_mean": "Min temperature",
    "rh2m_mean": "Humidity",
    "solar_mean": "Solar radiation",
    "district": "District",
    "scheme": "Irrigation scheme",
    "season": "Season",
}
SCHEME_LABELS = {"major": "Major irrigation", "minor": "Minor irrigation", "rainfed": "Rainfed"}


@st.cache_resource
def resources():
    return load_bundle(), load_history()


bundle, history = resources()
meta = bundle["meta"]

st.title("🌾 Paddy Yield LK")
st.caption("District-level paddy yield forecasts for Sri Lanka · trained on Department of Census and Statistics "
           f"crop-cutting survey data, {history['season_label'].iloc[0]} to {meta['last_season_in_data']}")

last = history.sort_values("season_order").iloc[-1]
last_season = Season(last["season"], int(last["cult_year"]))
upcoming = [Season("Yala", last_season.cult_year) if last_season.name == "Maha"
            else Season("Maha", last_season.cult_year + 1)]
upcoming.append(Season("Maha", upcoming[0].cult_year + 1) if upcoming[0].name == "Yala"
                else Season("Yala", upcoming[0].cult_year))
past = [Season(s, int(y)) for s, y in
        history[["season", "cult_year", "season_order"]].drop_duplicates().sort_values("season_order",
                                                                                         ascending=False)[
            ["season", "cult_year"]].itertuples(index=False)]

with st.sidebar:
    st.header("Inputs")
    recent = history[history["season_order"] >= history["season_order"].max() - 3]
    districts = sorted(recent["district"].unique())
    district = st.selectbox("District", districts, index=districts.index("Anuradhapura"),
                            help="Mahaweli H and Udawalawe were reported separately only until 2018; "
                                 "they are in the training data but not offered for new forecasts.")
    schemes = sorted(recent.loc[recent["district"] == district, "scheme"].unique())
    scheme = st.selectbox("Irrigation scheme", schemes, format_func=SCHEME_LABELS.get)
    hist_ds = history[(history["district"] == district) & (history["scheme"] == scheme)]
    grown = set(hist_ds["season"])
    choices = [s for s in upcoming if s.name in grown] + [s for s in past if s.order in set(hist_ds["season_order"])]
    season_pick = st.selectbox("Season", choices, format_func=lambda s: s.label + (
        "  (forecast)" if s in upcoming else "  (backtest)"))
    same = hist_ds[hist_ds["season"] == season_pick.name].sort_values("season_order")
    default_sown = float(same["sown_ha"].iloc[-1]) if len(same) else float(hist_ds["sown_ha"].median())
    sown = st.number_input("Sown extent (hectares)", min_value=1.0, value=float(round(default_sown)), step=100.0)
    has_weather = "rain_mm" in history.columns
    rain = st.slider("Expected seasonal rainfall vs normal (%)", -60, 60, 0, step=5, disabled=not has_weather,
                     help="0 = the district's average rainfall for this season. "
                          "Other weather inputs use the district's seasonal averages.")

pred = predict(district, scheme, season_pick.name, season_pick.cult_year, sown, rain, bundle, history)
actual_row = hist_ds[hist_ds["season_order"] == season_pick.order]
actual = float(actual_row["avg_yield_kg_ha"].iloc[0]) if len(actual_row) else None

c1, c2, c3, c4 = st.columns(4)
c1.metric("Predicted yield", f"{pred.yield_kg_ha:,.0f} kg/ha")
c2.metric("80% range", f"{pred.p10:,.0f} – {pred.p90:,.0f}")
c3.metric("Production if all sown area is harvested", f"{pred.production_t:,.0f} t")
if actual is not None:
    c4.metric("Actual (DCS)", f"{actual:,.0f} kg/ha", delta=f"{pred.yield_kg_ha - actual:+,.0f} error",
              delta_color="off")
    tp_path = ROOT / "reports" / "test_predictions.csv"
    tp = pd.read_csv(tp_path) if tp_path.exists() else pd.DataFrame(columns=["season_label", "district", "scheme"])
    oos = tp[(tp["season_label"] == season_pick.label) & (tp["district"] == district) & (tp["scheme"] == scheme)]
    if len(oos):
        r = oos.iloc[0]
        st.info(f"Honest backtest: the model trained only on seasons up to {meta['split']['valid_end_cult_year']} "
                f"predicted **{r['predicted']:,.0f} kg/ha** (range {r['p10']:,.0f}–{r['p90']:,.0f}) for this season; "
                f"the actual was {actual:,.0f}. The headline number above comes from the deployed model, which has "
                "already seen this season.")
    else:
        st.warning("This season is part of the training data, so the prediction above is an in-sample fit, "
                   "not a forecast.")
else:
    prev = same["avg_yield_kg_ha"].iloc[-1] if len(same) else None
    if prev is not None:
        c4.metric(f"vs last {season_pick.name}", f"{prev:,.0f} kg/ha",
                  delta=f"{pred.yield_kg_ha - prev:+,.0f} kg/ha")

tab1, tab2, tab3, tab4 = st.tabs(["History", "Why this prediction", "Model card", "Monitoring"])

with tab1:
    h = hist_ds.sort_values("season_order")[["season_label", "season", "season_order", "avg_yield_kg_ha"]]
    base = alt.Chart(h).mark_line(point=True).encode(
        x=alt.X("season_label:N", sort=list(h["season_label"]), title=None),
        y=alt.Y("avg_yield_kg_ha:Q", title="Yield (kg/ha)", scale=alt.Scale(zero=False)),
        color=alt.Color("season:N", title="Season"),
        tooltip=["season_label", alt.Tooltip("avg_yield_kg_ha:Q", format=",.0f")],
    )
    p = pd.DataFrame([{"season_label": season_pick.label, "y": pred.yield_kg_ha, "lo": pred.p10, "hi": pred.p90}])
    order = list(h["season_label"]) + ([season_pick.label] if season_pick.label not in set(h["season_label"]) else [])
    band = alt.Chart(p).mark_rule(strokeWidth=3, color="#888").encode(
        x=alt.X("season_label:N", sort=order), y="lo:Q", y2="hi:Q")
    dot = alt.Chart(p).mark_point(shape="diamond", size=160, filled=True, color="black").encode(
        x=alt.X("season_label:N", sort=order), y="y:Q",
        tooltip=[alt.Tooltip("y:Q", title="prediction", format=",.0f")])
    st.altair_chart((base + band + dot).properties(height=380), width="stretch")
    st.caption(f"{district} · {SCHEME_LABELS[scheme]}. The diamond is the prediction; the grey bar is the 80% range.")

with tab2:
    d = pred.drivers.head(8)
    df = pd.DataFrame({"feature": [FEATURE_LABELS.get(k, k) for k in d.index], "effect": d.values,
                       "value": [str(pred.features[k]) if k in pred.features else "" for k in d.index]})
    df["direction"] = df["effect"].map(lambda v: "raises" if v > 0 else "lowers")
    chart = alt.Chart(df).mark_bar().encode(
        x=alt.X("effect:Q", title="Effect on predicted yield (kg/ha)"),
        y=alt.Y("feature:N", sort=list(df["feature"]), title=None),
        color=alt.Color("direction:N", scale=alt.Scale(domain=["raises", "lowers"], range=["#2a9d8f", "#e76f51"]),
                        legend=None),
        tooltip=["feature", "value", alt.Tooltip("effect:Q", format="+,.0f")],
    )
    st.altair_chart(chart.properties(height=320), width="stretch")
    st.caption(f"SHAP contributions from the {meta['selected_model']} model: how far each input moves this "
               "prediction away from the model's average.")

with tab3:
    rows = []
    for name, r in meta["metrics"].items():
        rows.append({"model": name, "valid MAE": r["valid"]["MAE"], "test MAE": r["test"]["MAE"],
                     "test MAPE %": r["test"]["MAPE_pct"], "test R²": r["test"]["R2"],
                     "test MAE excl. 2021/22 ban": r["test_excl_fert_ban"]["MAE"]})
    st.dataframe(pd.DataFrame(rows).set_index("model"), width="stretch")
    iv = meta["interval"]
    st.markdown(
        f"""
- **Selected model:** `{meta['selected_model']}` · version `{meta['model_version']}` · trained {meta['trained_at_utc']}
- **Split by time:** train ≤ {meta['split']['train_end_cult_year']},
  validation ≤ {meta['split']['valid_end_cult_year']}, test after that ({meta['rows']['test']} rows).
  Hyperparameters tuned with Optuna on validation only.
- **80% interval:** {iv['method']}; test coverage {iv['test_coverage']:.0%}
  ({iv['test_coverage_excl_fert_ban']:.0%} excluding the 2021/22 fertiliser-ban season).
- **Data:** DCS paddy statistics + NASA POWER weather · data hash `{meta['data_sha256_12']}`
- **Limitations:** survey-based yields; weather at one point per district; the 2021/22 chemical-fertiliser ban
  was a shock with no precedent in the training data, so errors that season are large.
"""
    )

with tab4:
    drift_path = ROOT / "reports" / "drift_report.json"
    if drift_path.exists():
        drift = json.loads(drift_path.read_text())
        st.markdown(f"**Latest check:** {drift['checked_at_utc']} · newest season `{drift['current_season']}` · "
                    f"status **{drift['status']}**")
        if drift.get("performance"):
            perf = drift["performance"]
            st.markdown(f"MAE on newest season: **{perf['current_mae']:.0f}** kg/ha vs test MAE "
                        f"{perf['reference_mae']:.0f} (ratio {perf['ratio']:.2f})")
        st.dataframe(pd.DataFrame(drift["features"]).set_index("feature"), width="stretch")
        st.caption("PSI < 0.1 stable · 0.1–0.25 moderate shift · > 0.25 large shift (diagnostic only). New seasons or "
                   "a jump in error on the newest season trigger the retraining workflow.")
    else:
        st.info("No drift report yet. Run `python -m src.monitor`.")
