# Paddy Yield LK 🌾

**District-level paddy (rice) yield forecasting for Sri Lanka**, built from 43 seasons (2004/05–2025/26) of official Department of Census and Statistics (DCS) crop-cutting survey data and NASA POWER seasonal weather.

Pick a district, an irrigation scheme (major / minor / rainfed), a season (Maha / Yala), the sown extent and the expected rainfall. The app predicts the **average yield (kg/ha)** with an **80% prediction range**, the expected production, and **why** the model made that prediction.

| | Link |
|---|---|
| 🚀 Live app | https://13-54-246-60.sslip.io |
| 📦 Dataset | [`data/processed/paddy_yield_lk.csv`](data/processed/paddy_yield_lk.csv) · [data card](DATA_CARD.md) |
| 🐳 Container | `ghcr.io/ashfaknawshad/paddy-yield-lk:latest` |

## Why it matters

Rice is Sri Lanka's staple food, grown on up to about 0.8 million hectares in a Maha season, mostly by smallholder farmers. Early, district-level estimates of yield help plan imports and buffer stocks, fertiliser and seed distribution, and support for farmers. The 2021/22 chemical-fertiliser ban, when the national Maha yield fell by about 37% (4,492 to 2,819 kg/ha), showed how costly a surprise can be.

## Results

Time-based split (never random): train 2004/05 Maha–2018 Yala, validation 2018/19 Maha–2021 Yala, test 2021/22 Maha–2025/26 Maha.

| Model | Validation MAE | Test MAE | Test MAPE % | Test R² | Test MAE excl. 2021/22 ban |
|---|---|---|---|---|---|
| Baseline: same season last year | 555 | 732 | 23.2 | -0.02 | 641 |
| Baseline: ridge regression | 508 | 609 | 21.3 | 0.25 | 487 |
| LightGBM | 521 | 606 | 21.0 | 0.25 | 489 |
| CatBoost | 521 | 591 | 20.4 | 0.28 | 478 |
| **LightGBM + CatBoost ensemble (selected)** | 518 | 596 | 20.6 | 0.27 | 481 |

MAE is in kg/ha. The 80% interval covered 78% of test rows (85% excluding the ban season).

- The ensemble's test MAE is 19% lower than the seasonal naive forecast, and it beats that forecast on every test season after 2021/22 Maha.
- Ridge regression is close: it scores better on validation (508 vs 518) and slightly worse on the test seasons (609 vs 596).
- In a year-by-year [walk-forward comparison](reports/walkforward.md) over 2013-2021, the ensemble's error was about 5% lower than ridge and it won 6 of 9 years. Settings were tuned on 2019-2021, so this is supporting evidence.
- Past yields carry most of the signal. Removing weather raises the ensemble's walk-forward error only slightly (451 to 453).
- A fertiliser-ban flag was tried and removed: it is zero in all training years and made no difference.
- The test scores use the weather actually observed in each season, so a forecast made before the season, with assumed weather, is likely to be less accurate.
- The 2021/22 fertiliser-ban season had no precedent in the training data, so every model misses it; it is reported separately.
- The 80% interval uses LightGBM quantile models plus a split-conformal correction learned on the validation seasons.

## How it works

```
DCS season PDFs ──► parse_dcs.py ──► tidy table (season × district × scheme)
                                        │  checks: parts sum to totals, production = nett area × yield,
                                        │  all 43 seasons reconcile with the official Sri Lanka totals
NASA POWER API ──► weather.py ──► seasonal rain / temperature / humidity / radiation
                                        ▼
                         build_dataset.py + validate.py ──► data/processed/paddy_yield_lk.csv
                                        ▼
                     features.py (lags, trends, area shares, weather; no post-harvest columns)
                                        ▼
       train.py: naive & ridge baselines · LightGBM & CatBoost tuned with Optuna · ensemble
                 · quantile + conformal intervals · MLflow tracking · model.joblib + metadata.json
                                        ▼
         app/streamlit_app.py (forecast, history, SHAP drivers, model card, monitoring tab)
                                        ▼
       monitor.py (PSI drift + error on newest season) ──► retrain workflow ──► champion/challenger gate
```

### Model choice

- **Why gradient-boosted trees:** about 3,000 tabular rows with strong interactions (district × scheme × season) and missing lags. Boosted trees handle that well, need no scaling, and allow exact per-prediction explanations (SHAP). Deep learning is unnecessary for data of this size, and the brief excludes it.
- **Why both LightGBM and CatBoost:** CatBoost's ordered target statistics suit the high-cardinality `district` feature, while LightGBM gives fast quantile models. The winner is chosen on the validation seasons only.
- **Baselines:** a seasonal naive forecast (same district, scheme and season last year) and ridge regression.
- **Tuning:** Optuna TPE search on validation MAE: 40 trials for LightGBM and 13 for CatBoost.

### Leakage control

`harvested_ha`, nett harvested extent and production are known only after harvest, so they are never used as inputs (a unit test enforces this). All lag features use earlier seasons only, also tested.

## MLOps

| Concern | Implementation |
|---|---|
| Reproducible pipeline | `download_dcs → parse_dcs → weather → build_dataset → train → monitor`, config in `configs/config.yaml` |
| Data validation | `src/validate.py` schema and range checks; parser consistency checks and a review file |
| Experiment tracking | MLflow (SQLite backend `mlflow.db`): parameters, metrics and artifacts per run |
| Model registry (lightweight) | `models/model.joblib` + `models/metadata.json` (version, data hash, params, metrics) |
| CI | GitHub Actions: ruff, 33 unit/data/model tests, full re-parse of all PDFs |
| CD | Docker image built, smoke-tested and pushed to GHCR on changes; one-command VPS deploy and update (`deploy/bootstrap.sh`) |
| Monitoring | `src/monitor.py`: PSI data drift per feature (diagnostic) and MAE on the newest season vs test MAE, shown in the app |
| Retraining | Monthly / on new season PDF: rebuild → check for new seasons or higher error → train challenger → score both on seasons neither has seen → pull request if the challenger is no worse |

DCS publishes a new season about twice a year, so the system stays useful: add that season's PDF link to `configs/dcs_pdf_urls.txt`, run `python -m src.download_dcs`, and commit the new PDF; the retrain workflow then takes over. Monitoring runs in GitHub Actions rather than on the server, so a 4 GB VPS or the free Streamlit tier only has to serve predictions.

## Host on a VPS

On a fresh Ubuntu or Debian server with ports 80 and 443 open:

```bash
curl -fsSL https://raw.githubusercontent.com/ashfaknawshad/paddy-yield-lk/main/deploy/bootstrap.sh | bash
```

The script installs Docker if needed, builds the app and serves it over HTTPS through Caddy. To use your own domain, point its A record at the server and put `DOMAIN=paddy.example.com` before `bash`. Run the same command again to update.

## How current is the data?

The newest season is **2025/26 Maha**, the latest one listed on the DCS paddy statistics page when checked on 5 December 2026. The 2026 Yala table was not listed yet. When it appears, add its PDF link to `configs/dcs_pdf_urls.txt`, then download, rebuild and retrain.

## Run it yourself

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt

python -m src.download_dcs      # 43 season PDFs (a Sri Lankan connection may be needed)
python -m src.parse_dcs         # -> data/interim/dcs_paddy_long.csv
python -m src.weather           # -> data/interim/weather_seasonal.csv
python -m src.build_dataset     # -> data/processed/paddy_yield_lk.csv
python -m src.train             # -> models/, reports/, mlflow.db
python -m src.monitor           # -> reports/drift_report.*
python -m src.ablation          # -> reports/walkforward.md
pytest -q
streamlit run app/streamlit_app.py
```

Docker: `docker compose up --build`, then open http://localhost:8501.

## Repository layout

```
app/streamlit_app.py      web app            src/features.py      feature engineering
src/download_dcs.py       PDF download       src/train.py         training, tuning, evaluation
src/parse_dcs.py          PDF parsing        src/predict.py       inference + SHAP
src/weather.py            NASA POWER         src/monitor.py       drift + performance monitoring
                                               src/ablation.py      walk-forward comparison
src/build_dataset.py      merge + validate   src/compare_models.py champion/challenger gate
configs/                  config, PDF URLs   ops/github-workflows/ CI, Docker and retrain workflows
tests/                    unit, data and model tests
notebooks/eda.ipynb       exploratory analysis (figures in reports/figures/)
notebooks/evaluation.ipynb  test errors, prediction ranges, SHAP and LIME
```

## Limitations and future work

- Yields are survey estimates; weather is taken at one point per district, not averaged over paddy land.
- The forecast assumes seasonal-average weather unless the user changes the rainfall slider. Seasonal climate forecasts (e.g. from the Department of Meteorology) could replace that.
- Policy shocks such as the fertiliser ban cannot be learned from history; a scenario input could help.
- Future work: satellite vegetation indices (NDVI) during the season, fertiliser and price data, DS-division level data.

## Author and credits

Ashfak N.A.M (235508K), University of Moratuwa, Machine Learning continuous assessment, 2026.

Data: Department of Census and Statistics, Sri Lanka (paddy statistics); NASA Langley Research Center POWER Project (weather). Libraries: pandas, pdfplumber, scikit-learn, LightGBM, CatBoost, Optuna, MLflow, Streamlit, Altair. AI assistance (Claude) was used as a coding copilot; design decisions are explained in the report.
