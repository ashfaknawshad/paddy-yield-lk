# Drift report: 2025/26 Maha

- Checked: 2026-12-04T16:15:22+00:00
- Model version: 202612041615
- **Status: retrain recommended**
  - large drift in 11 of 17 features: rain_max_month_mm, rain_anomaly_pct, rain_mm, solar_mean, t2m_max_mean, rain_min_month_mm, t2m_mean, t2m_min_mean, sown_change_same_season, rh2m_mean, district_prev_season

MAE on 2025/26 Maha: 475.3 kg/ha (test MAE 600.2432, ratio 0.792)

| feature | PSI | level |
|---|---|---|
| rain_max_month_mm | 7.477 | large |
| rain_anomaly_pct | 5.99 | large |
| rain_mm | 5.08 | large |
| solar_mean | 3.983 | large |
| t2m_max_mean | 2.838 | large |
| rain_min_month_mm | 2.358 | large |
| t2m_mean | 1.986 | large |
| t2m_min_mean | 1.912 | large |
| sown_change_same_season | 1.818 | large |
| rh2m_mean | 1.75 | large |
| district_prev_season | 1.482 | large |
| roll3_same_season | 0.244 | moderate |
| lag_prev_season | 0.198 | moderate |
| lag_same_season_1y | 0.184 | moderate |
| sown_ha | 0.174 | moderate |
| log_sown_ha | 0.174 | moderate |
| scheme_share | 0.12 | moderate |
