# AC-Models

Ties two public datasets together to study how **US power demand**, **outdoor
climate**, and **fan-coil-unit (FCU) faults** interact, and to recommend an
FCU configuration per US balancing authority (BA).

Datasets
- **EIA-930 daily region demand** (2020–2026): `v2/electricity/rto/daily-region-data`, ~147k deduped rows across ~67 BAs. *(The raw API returns 5 rows per date/respondent, one per US timezone — `fetch_eia` pins `facets[timezone][]=Eastern` server-side and drops any residual duplicates.)*
- **LBNL FCU FDD dataset** (2018, 1-min resolution): 1 fault-free + 48 fault scenarios across 7 families (airflow, fouling, damper, sensor, valve, control).

## Pipeline

```
EIA API ─► fetch_eia ────► data/raw/eia/eia930_daily_demand.parquet
LBNL CSVs ► load_fdd ────► data/processed/fdd_hourly.parquet  (hourly means)
                             │
                             ├─► train_fault_model ► models/fault_family_clf.joblib
                             └─► risk_model        ► models/risk_weather.joblib
                                                     (family-given-weather + OAT-band impact table)
                                                               │
                EIA demand ─────────── recommend ──────────────┘
                                         ▼
                         reports/regional_recommendations.csv
```

## Quickstart

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env       # paste EIA_API_KEY

# Fetch everything (EIA API is slow ~20-40s / 5000-row page, ~10-20 min total
# for the timezone-deduped ~30 pages over 2020-2026)
python -m src.fetch_eia --start 2020-01-01 --end 2026-01-01

# LBNL FDD loader: ~45s, produces ~50 MB hourly parquet
python -m src.load_fdd

# Models
python -m src.train_fault_model   # 6-way fault family classifier
python -m src.risk_model          # weather risk + OAT-band impact table

# Final regional recommendations CSV
python -m src.recommend
```

Or step through `notebooks/ac_power_fault_analysis.ipynb`.

## What the models tell us

### 1. Full-sensor fault classifier (`fault_family_clf`)
HistGradientBoosting over 25 FCU instrument channels + derived deltas.
Evaluated with a **per-fault-label temporal split** (first 80% of each
fault CSV by timestamp → train, last 20% → test), which prevents the
minute-to-minute leakage a random stratified split would produce:

| family  | precision | recall | f1   | support |
|---------|-----------|--------|------|---------|
| airflow | 0.59 | 0.65 | 0.62 | 8,760 |
| control | 0.69 | 0.60 | 0.64 | 5,256 |
| damper  | 0.72 | 0.73 | 0.73 | 14,016 |
| fouling | 0.73 | 0.66 | 0.69 | 21,024 |
| none    | 0.99 | 0.91 | 0.95 | 1,752 |
| sensor  | 1.00 | 1.00 | 1.00 | 7,008 |
| valve   | 0.83 | 0.89 | 0.86 | 28,032 |

**Overall: 77.3% accuracy, macro F1 = 0.78.** Sensor bias faults are
trivial to spot, valves and the fault-free class are still strong, and
airflow / damper / fouling are the harder families under an honest
temporal split. (An older random split reported 82% / 0.80 — those
numbers overstated generalisation because adjacent minutes leaked.)

### 2. Weather-only risk model (`risk_weather.joblib`)

The weather-only P(fault|weather) is meaningless on this dataset (the
LBNL corpus is 48 faulty + 1 fault-free files — label prevalence is
dictated by which file a row came from, not by weather). So the risk
bundle instead contains two *useful* things:

**a) Family-given-weather classifier.** Accuracy 33% across 6 classes
vs 16.7% chance ≈ 2× baseline — different fault families really do
dominate in different climates.

**b) OAT-band impact table** (excess zone-comfort deviation, °F):

| fault_family | freeze | cold | mild | warm | hot  | extreme_hot |
|--------------|-------:|-----:|-----:|-----:|-----:|------------:|
| airflow      | 0.00   | 0.00 | 0.10 | 0.17 | 0.27 | 0.50        |
| control      | 2.13   | 0.81 | 1.81 | 2.59 | 2.92 | **4.58**    |
| damper       | **8.64** | 2.62 | 0.09 | 0.01 | 0.10 | 0.76        |
| fouling      | 0.00   | 0.00 | 0.00 | 0.00 | 0.00 | 0.00        |
| sensor       | 0.00   | 0.31 | 0.13 | 0.00 | 0.03 | 0.00        |
| valve        | 1.07   | 1.02 | 1.79 | 3.17 | 3.96 | **6.26**    |

Reading: valve stuck/leak faults put an FCU up to **6°F off setpoint** in
extreme heat, damper faults are catastrophic in freezing conditions, and
control instability is chronic year-round.

### 3. Recommendation module (`src/recommend.py`)

For each EIA respondent:
1. Build a monthly load-ratio profile → classify regime
   (`cooling_dominated` / `heating_dominated` / `balanced`).
2. Merge with a monthly OAT + humidity climatology (`CLIMATOLOGY` dict,
   hand-seeded for ~17 major BAs, US-average fallback otherwise).
3. Run the family-given-weather classifier on each month to get
   `top_family`, `top_family_prob`.
4. Combine with the OAT-band impact table → `expected_excess_dev` in °F.
5. Multiply by a deterministic climate-stress index (distance from
   72°F / 50% RH, with extra penalty for hot+humid and arid extremes).
6. Demand-weight over months → `weighted_risk_score`.
7. Pick the unit from `UNIT_CATALOG` that minimizes
   `risk_score × regime_bias × humidity_factor × family_resilience`.

Output columns in `reports/regional_recommendations.csv`:

| column | meaning |
|---|---|
| `respondent` | EIA BA code |
| `summer_idx`, `winter_idx` | demand / annual-mean ratio |
| `regime` | cooling / heating / balanced |
| `weighted_risk_score` | demand-weighted risk (°F · (1+stress)) |
| `peak_risk_month` | month where risk peaks |
| `dominant_fault_family` | most likely family across the year |
| `recommended_unit` | best pick from `UNIT_CATALOG` |
| `expected_annual_risk` | risk after applying chosen unit's bias/resilience |

## Caveats / honest limitations

- LBNL is **one simulated building, one year**. Impact magnitudes are
  relative, not calibrated to real-world failure rates. Treat the
  numbers as a risk index, not a probability.
- Climatology is coarse and shipped in-code. Replace
  `CLIMATOLOGY` / `HUMIDITY` in `src/recommend.py` with NOAA NCDC
  monthly normals for production.
- Fault-family distribution in the dataset is uneven (valves are the
  largest class), which biases the `dominant_fault_family` output
  toward valves. If you want unbiased priors, pass
  `class_weight='balanced'` to the risk classifier.
- The EIA API throttles hard under load — expect 20–60 s per
  5000-row page. With `fetch_eia`'s default Eastern-timezone pin the
  full 2020–2026 pull is ~30 pages (~10–20 min). Without the timezone
  pin it balloons to ~148 pages (~1–2 h) due to 5× timezone fanout.

## Repo layout

```
src/
  config.py           paths, fault taxonomy
  fetch_eia.py        v2 API pagination with retry
  load_fdd.py         downsample 48 LBNL csvs to hourly + fault label
  features.py         time + physics-derived features
  train_fault_model.py  full-sensor fault classifier
  risk_model.py       weather risk + OAT-band impact table
  recommend.py        per-BA recommendation module
data/
  raw/eia/            cached EIA parquet/csv
  processed/          fdd_hourly.parquet
models/               trained joblib bundles
reports/              classification reports, recommendations CSV, figures
notebooks/            ac_power_fault_analysis.ipynb
tests/                pytest suite (10 tests, covers config, features,
                      load_fdd, recommend, risk_model)
```

## Tests

```bash
pip install pytest
pytest tests/ -v
```

All 10 tests are data-agnostic — they run without the EIA fetch or the
LBNL dataset.
