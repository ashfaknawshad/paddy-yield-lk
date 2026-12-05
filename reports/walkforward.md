# Walk-forward comparison

Each year is predicted from earlier years only. MAE in kg/ha, pooled over rows.

## 2013-2021

| Features | Ensemble MAE | Ridge MAE | Years ensemble beats ridge |
|---|---|---|---|
| model features | 450.8 | 476.1 | 6 of 9 |
| with fertiliser-ban flag | 450.8 | 476.1 | 6 of 9 |
| without weather | 452.9 | 460.7 | 4 of 9 |
| without past yields | 482.8 | 508.7 | 7 of 9 |

## 2013-2018 (before the tuning window)

| Features | Ensemble MAE | Ridge MAE | Years ensemble beats ridge |
|---|---|---|---|
| model features | 424.3 | 466.3 | 5 of 6 |
| with fertiliser-ban flag | 424.3 | 466.3 | 5 of 6 |
| without weather | 428.8 | 438.7 | 3 of 6 |
| without past yields | 463.0 | 493.9 | 5 of 6 |
