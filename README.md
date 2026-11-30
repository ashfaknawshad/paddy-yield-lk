# Paddy Yield LK 🌾

**District-level paddy (rice) yield forecasting for Sri Lanka**, built from official Department of Census and Statistics (DCS) crop-cutting survey data and NASA POWER seasonal weather.

Given a district, an irrigation scheme (major / minor / rainfed), a season (Maha / Yala), the planned sown extent and the expected seasonal weather, the model predicts the **average yield (kg/ha)** with a **prediction interval**, and from that the expected production.

> Rice is Sri Lanka's staple food. Better early estimates of district yields help plan imports, storage, fertiliser distribution and support for farmers, especially after shocks such as the 2021/22 fertiliser policy change and the 2022 economic crisis.

| | Link |
|---|---|
| 📦 Dataset | _coming soon (Kaggle / Hugging Face)_ |
| 🚀 Live app | _coming soon_ |
| 📄 Report | _coming soon_ |

---

## Project status

- [x] Repository structure, configuration and CI
- [x] DCS PDF downloader and parser (with automatic consistency checks)
- [x] NASA POWER weather download and seasonal aggregation
- [ ] Merge, feature engineering and data validation
- [ ] Dataset published with data card
- [ ] Baselines (seasonal naive, linear regression)
- [ ] LightGBM and CatBoost with Optuna tuning, time-based validation
- [ ] Prediction intervals (quantile models) and SHAP explanations
- [ ] FastAPI service and Streamlit app
- [ ] Docker, CI/CD and public deployment
- [ ] Drift monitoring and season-release retraining workflow

## Data sources

| Source | What it provides |
|---|---|
| [DCS Paddy Statistics](https://www.statistics.gov.lk/Agriculture/StaticalInformation/PaddyStatistics) | Sown extent, harvested extent, average yield and production by district and irrigation scheme, per season |
| [NASA POWER](https://power.larc.nasa.gov/) (monthly point API) | Rainfall, temperature, humidity and solar radiation at each district's main town, aggregated to seasons |

See [`DATA_CARD.md`](DATA_CARD.md) for column definitions and known limitations.

## Repository layout

```
configs/config.yaml        paths, sources, season months, split years
src/download_dcs.py        download DCS paddy PDFs
src/parse_dcs.py           parse PDFs -> data/interim/dcs_paddy_long.csv (+ review file)
src/weather.py             NASA POWER -> data/interim/weather_seasonal.csv
src/districts.py           district names, aliases, coordinates
src/utils.py               config loading, season parsing
tests/                     unit tests (run in CI)
data/raw/pdfs/             original DCS PDFs
data/processed/            final modelling dataset
```

## Setup

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

## Run the data pipeline

```bash
python -m src.download_dcs     # needs a Sri Lankan connection; or use --urls links.txt
python -m src.parse_dcs        # writes the tidy table and a review file
python -m src.weather          # downloads and caches NASA POWER data
pytest -q
```

Rows the parser cannot read with confidence are never guessed; they go to `data/interim/dcs_parse_review.csv` for manual checking.

## Season convention

`cult_year` follows the DCS cultivation year: **Maha 2018/19** (Oct 2018 to Mar 2019) and **Yala 2019** (Apr to Sep 2019) both have `cult_year = 2019`, and Maha comes first.

## Author

Ashfak N.A.M (235508K), University of Moratuwa. Machine Learning continuous assessment, 2026.

## Acknowledgements

Data: Department of Census and Statistics, Sri Lanka; NASA Langley Research Center POWER Project. AI assistance (Claude) was used as a coding copilot; all design decisions are documented in the report.
