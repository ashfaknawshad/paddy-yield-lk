# Data Card: Sri Lanka District Paddy Yield (draft)

_Draft. Record counts and the published link will be filled in once the dataset is built._

## Summary

Seasonal paddy statistics for every district of Sri Lanka, split by irrigation scheme, joined with seasonal weather.

- **Unit of observation:** one season × district × irrigation scheme
- **Seasons covered:** _TBD_ (Maha and Yala)
- **Number of records:** _TBD_
- **Licence:** source data is public government statistics (DCS) and NASA POWER (open); this compiled dataset is released under CC BY 4.0 with attribution to both sources.

## Sources

1. Department of Census and Statistics (DCS), Sri Lanka: *Paddy Statistics, extent sown, harvested, average yield and production by district*, per season. Yield comes from the Crop Estimation (crop-cutting) Survey.
2. NASA POWER monthly point API (community `AG`), queried at each district's main town.

## Columns (planned)

| Column | Type | Description |
|---|---|---|
| `cult_year` | int | DCS cultivation year (Maha Y-1/Y and Yala Y share `cult_year = Y`) |
| `season` | str | `Maha` (Oct to Mar, north-east monsoon) or `Yala` (Apr to Sep, south-west monsoon) |
| `season_label` | str | e.g. `2018/19 Maha`, `2019 Yala` |
| `season_order` | int | sortable season index |
| `district` | str | one of 25 districts (+ Kalmunai, which DCS reports separately in some years) |
| `scheme` | str | `major`, `minor` (irrigation schemes) or `rainfed` |
| `sown_ha` | float | extent sown (hectares) |
| `harvested_ha` | float | extent harvested (hectares); **known only after the season, not a model input** |
| `avg_yield_kg_ha` | float | **target**: average yield (kg/ha) |
| `production_mt` | float | harvested_ha × avg_yield_kg_ha / 1000 (metric tonnes) |
| `rain_mm` | float | total seasonal rainfall (mm) |
| `rain_anomaly_pct` | float | seasonal rainfall vs the district's mean for that season (%) |
| `t2m_mean`, `t2m_max_mean`, `t2m_min_mean` | float | mean daily, max and min air temperature at 2 m (°C) |
| `rh2m_mean` | float | relative humidity at 2 m (%) |
| `solar_mean` | float | all-sky surface shortwave radiation (kWh/m²/day) |

## Known limitations

- DCS yields are **survey estimates**, not complete measurements.
- Weather is taken at a **single point per district** (the main town), not averaged over paddy land.
- District boundaries and reporting units changed over time (e.g. Kalmunai reported separately from Ampara in some seasons).
- Some PDF rows could not be parsed automatically; they are listed in the review file and were checked or excluded manually.
- Small dataset (a few thousand rows), so results are sensitive to how the train, validation and test seasons are chosen.
