# AC-Models — run summary
_Generated 2026-04-18_

## Data
- EIA-930 daily demand: **73,385** rows, **67** BAs, 2023-01-01 → 2026-01-01.
- Processed FDD hourly parquet: **429,240** rows × 33 cols, **49** unique fault labels.

## Fault-family classifier
- macro_f1 = **0.7840**
- split strategy: per-label temporal hold-out.

## Top-5 lowest-risk BAs
| respondent | regime | recommended_unit | expected_annual_risk | expected_5yr_cost_usd |
| --- | --- | --- | --- | --- |
| LDWP | cooling_dominated | AridClimate-FCU | 0.8103 | 9,621.47 |
| CISO | cooling_dominated | HighHumidity-FCU | 0.8526 | 10,072.46 |
| EPE | cooling_dominated | AridClimate-FCU | 0.8942 | 9,877.18 |
| BANC | cooling_dominated | HighHumidity-FCU | 0.9107 | 10,240.96 |
| PNM | cooling_dominated | AridClimate-FCU | 0.9262 | 9,974.84 |

## Top-5 highest-risk BAs
| respondent | regime | recommended_unit | expected_annual_risk | expected_5yr_cost_usd |
| --- | --- | --- | --- | --- |
| NWMT | heating_dominated | AridClimate-FCU | 1.6004 | 12,031.34 |
| WAUW | balanced | AridClimate-FCU | 1.5854 | 11,985.54 |
| MISO | cooling_dominated | HighHumidity-FCU | 1.5571 | 12,115.49 |
| ISNE | balanced | HighHumidity-FCU | 1.4843 | 11,904.56 |
| AVA | heating_dominated | AridClimate-FCU | 1.4290 | 11,508.30 |

## Artefacts
- reports/figures/monthly_demand_shape.png
- reports/figures/expected_risk_by_ba.png
- reports/figures/cost_vs_risk.png
- reports/regional_recommendations.csv
- models/risk_weather.joblib
- models/fault_family_clf.joblib
