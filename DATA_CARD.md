# Data Card: Sri Lanka District Paddy Yield

Dataset file: [`data/processed/paddy_yield_lk.csv`](data/processed/paddy_yield_lk.csv)

## Summary

Seasonal paddy statistics for every district of Sri Lanka, split by irrigation scheme, joined with seasonal weather.

- **Unit of observation:** one season × district × irrigation scheme
- **Seasons covered:** 43 (2004/05 Maha to 2025/26 Maha)
- **Number of records:** 2,967 rows, 19 columns
- **Licence:** source data is public government statistics (DCS) and NASA POWER (open); this compiled dataset is released under CC BY 4.0 with attribution to both sources.

## Sources

1. Department of Census and Statistics (DCS), Sri Lanka: *Paddy Statistics, extent sown, harvested, average yield and production by district*, per season. Yield comes from the Crop Estimation (crop-cutting) Survey.
2. NASA POWER monthly point API (community `AG`), queried at each district's main town.

## Columns

| Column | Type | Description |
|---|---|---|
| `cult_year` | int | DCS cultivation year (Maha Y-1/Y and Yala Y share `cult_year = Y`) |
| `season` | str | `Maha` (Oct to Mar, north-east monsoon) or `Yala` (Apr to Sep, south-west monsoon) |
| `season_label` | str | e.g. `2018/19 Maha`, `2019 Yala` |
| `season_order` | int | sortable season index |
| `district` | str | 25 districts, plus Mahaweli H and Udawalawe, which DCS reported separately until 2018 |
| `scheme` | str | `major`, `minor` (irrigation schemes) or `rainfed` |
| `sown_ha` | float | extent sown (hectares) |
| `harvested_ha` | float | extent harvested (hectares); **known only after the season, not a model input** |
| `avg_yield_kg_ha` | float | **target**: average yield (kg/ha) |
| `source_file` | str | DCS PDF the row was parsed from |
| `rain_mm` | float | total seasonal rainfall (mm) |
| `rain_max_month_mm`, `rain_min_month_mm` | float | wettest and driest month in the season (mm) |
| `rain_anomaly_pct` | float | seasonal rainfall vs the district's mean for that season (%) |
| `t2m_mean`, `t2m_max_mean`, `t2m_min_mean` | float | mean daily, max and min air temperature at 2 m (°C) |
| `rh2m_mean` | float | relative humidity at 2 m (%) |
| `solar_mean` | float | all-sky surface shortwave radiation (MJ/m²/day) |

## Known limitations

- DCS yields are **survey estimates**, not complete measurements.
- Weather is taken at a **single point per district** (the main town), not averaged over paddy land.
- Reporting units changed over time (Mahaweli H and Udawalawe appear only in earlier seasons).
- Values are parsed automatically from PDFs. The parser checks them against totals and writes any failures to `data/interim/dcs_parse_review.csv`.
- Small dataset (a few thousand rows), so results are sensitive to how the train, validation and test seasons are chosen.
