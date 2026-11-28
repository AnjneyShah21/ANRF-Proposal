# CEA station-level daily generation: fixed 2025 holdout

**Classification:** public-data plant-level pilot with a fixed historical holdout. This is daily energy prediction from recent output and installed capacity. It is not weather-to-power forecasting, not a 15-minute benchmark, and not full ANRF validation.

## Public data and quality checks

The [India Data Portal state export](https://www.indiadataportal.com/dataset/power/resource/f009766a-c8b1-4322-91dd-f13dd653b45b) and [ISGS station export](https://www.indiadataportal.com/dataset/power/resource/9eef0369-a0ed-42c5-890e-e1f2bce2f6cf) identify the Central Electricity Authority (CEA) as source and list the Open Data Commons Attribution License. The [CEA daily report](https://cea.nic.in/daily-renewable-generation-report/?lang=en) labels generation in net million units (MU). The station export includes state, station, technology, operational capacity (MW), and actual daily generation.

The preparation script downloads both CSV exports. For this experiment, it selected 10 solar and 5 wind stations with records for every source report date from 2019-09-17 through 2024-12-31. Station selection used only pre-test data. It reindexes each station to daily rows and leaves dates without a source report missing; windows containing missing values are skipped rather than imputed. Solar and wind panels contain 22,980 and 11,490 rows through 2025-12-31. A separate nationwide daily series contains 2,498 rows from 2019-10-30 to 2026-11-22.

The source has data quality problems. We flag, without deleting the source values, any negative generation or any daily generation above `1.05 × capacity_MW × 24 / 1000 MU`. The 5% allowance is an analyst-chosen screening rule, not a CEA or ANRF rule. In the 2025 test year, 130 of 3,650 solar station-days (3.6%) exceeded this limit; no wind station-days did. The screened CSV preserves the original in `generation_reported_mu_day`, marks rows in `generation_qc_flag`, and sets the model input/target to missing for flagged values. Because windows need 30 consecutive usable days, the screened solar evaluation has 3,071 samples instead of 3,590. This screen does not prove the remaining rows are error-free.

Rebuild raw and screened public data with:

```bash
python3 scripts/prepare_cea_public_data.py
```

## Forecast setup

Separate compact temporal Transformer models were fitted for solar and wind. Inputs are the previous 30 days of reported generation and installed capacity; targets are daily station generation at 1-day and 7-day leads. There are no weather observations, weather forecasts, irradiance, wind-speed inputs, or plant coordinates in these runs.

The first training target dates are 2020-01-25 through 2023-12-31 (the input history starts in 2019); validation targets are in 2024; test targets are **2025-01-01 through 2025-12-31**. For multi-lead runs, a window is assigned to a split only when *every* lead target in that window falls inside the same date range. This avoids mixing pre-test targets into the test score. Models use a 30-day lookback, width 32, 5 epochs, batch size 128, and seed 7. The baseline repeats the latest observed generation. The additional seasonal baseline repeats generation from 365 days earlier. RMSE/MAE are MU/day; coverage is the fraction inside the nominal 5th–95th percentile interval.

### Raw reported values

| Technology | Lead (days) | Model RMSE | Persistence RMSE | Skill vs persistence | 365-day baseline RMSE | Skill vs 365-day baseline | Bias | 5–95% coverage | Test station-days |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Solar | 1 | 0.3451 | 0.3929 | +12.16% | 0.7429 | +53.54% | -0.0271 | 86.0% | 3,590 |
| Solar | 7 | 0.4278 | 0.5107 | +16.24% | 0.7386 | +42.08% | -0.0223 | 82.9% | 3,590 |
| Wind | 1 | 0.7951 | 0.7891 | -0.76% | 1.8671 | +57.42% | -0.2468 | 94.3% | 1,795 |
| Wind | 7 | 1.2215 | 1.5319 | +20.26% | 1.8747 | +34.84% | +0.1086 | 91.2% | 1,795 |

### Sensitivity after screening physically impossible records

| Technology | Lead (days) | Model RMSE | Persistence RMSE | Skill vs persistence | 365-day baseline RMSE* | Skill vs 365-day baseline* | Test samples kept |
|---|---:|---:|---:|---:|---:|---:|---:|
| Solar | 1 | 0.2423 | 0.2630 | +7.89% | 0.6875 | +64.48% | 3,071 / 3,590 |
| Solar | 7 | 0.3264 | 0.3893 | +16.15% | 0.6861 | +52.13% | 3,071 / 3,590 |
| Wind | 1 | 0.7647 | 0.7891 | +3.10% | 1.4507 | +47.28% | 1,795 / 1,795 |
| Wind | 7 | 1.2266 | 1.5319 | +19.93% | 1.4605 | +16.04% | 1,795 / 1,795 |

*The model and 365-day baseline scores use the same rows for each comparison. A few screened rows lack a valid year-ago observation, so the seasonal comparison sample is slightly smaller.

The raw model beats persistence for solar at both leads, and wind at seven days; it narrowly loses for wind at one day. After screening, the aggregate model beats persistence in all four comparisons. This result needs caution: station-level results are mixed, 2025 solar has many screened source records, and the wind 1-day improvement is small.

Across individual stations, the raw model beats persistence at 1/7 days for 7/10 and 9/10 solar stations, and 2/5 and 5/5 wind stations. After screening those counts are 7/10 and 7/10 solar, and 4/5 and 5/5 wind. One solar station (Renew Solar Power Pvt Ltd) has only 45 valid screened test windows because 91 of its 2025 reports exceed the screen; its site-level metric is not reliable. Per-station CSVs are provided: [raw solar](cea_solar_raw_per_station_2025.csv), [screened solar](cea_solar_qc_per_station_2025.csv), [raw wind](cea_wind_raw_per_station_2025.csv), and [screened wind](cea_wind_qc_per_station_2025.csv).

Solar intervals under-cover nominal 90% on raw data (about 83–86%); screening improves 1-day coverage but 7-day remains slightly low. The intervals are not calibrated. One year, 15 selected stations, and one random seed do not constitute robust operational validation.

## Reproduction

```bash
python3 scripts/prepare_cea_public_data.py
python3 -m adaptivegrid.cli train-csv data/processed/india_cea_solar_stations_daily.csv \
  --features generation_mu_day,capacity_mw --solar-col generation_mu_day \
  --lookback 30 --leads 1,7 --epochs 5 --width 32 --batch-size 128 \
  --train-end 2023-12-31 --validation-end 2024-12-31 \
  --test-start 2025-01-01 --test-end 2025-12-31 \
  --output artifacts/cea_solar_raw_eval_2025
```

Use the analogous wind file and `--wind-col` for the wind model. For the sensitivity run, use `india_cea_{solar,wind}_stations_physics_qc.csv` as input and an output directory ending in `_qc_eval_2025`.

Input CSV SHA-256 (raw solar/wind): `21c62e2595ea0d9bec2d6650f287e7d15b417c0657794f6002058313bffca66b` / `36354ac854f585f54511d65ad3abca618d04102a0c80f1fac2d7ad122a3b6bb8`. Screened solar/wind: `3281ff2f768362d9fed85017f73f0588a324c15aa543e51260b0b66a3a6bc2ab` / `3a1778db4396e08d5d236cebe10501c956f0a09fe3f3ba3c1053bb9ccaf233e3`. Run manifests and model checkpoints are local and git-ignored; SHA-256 values are recorded in the local `run.json` files.

Checkpoint SHA-256 (raw solar, raw wind, screened solar, screened wind): `4e28706c1808e242feb2fcb2ed43dc0a9a1a9816436255f3b794ee71fafcb3bf`, `250249cf59d37fe64c3fc186e3f74092ca4627383be5488a3474ce95d5b4d15d`, `8ee275a58e12946a20ba4816b5cee3cebb464fbcfee019015ee5d295427b2d22`, `a438a6c9517cc7170cad427d541ad6a773feb21da9e98a4c2e5931740adbf6b2`.

Per-station summaries can be recreated with `scripts/evaluate_station_model_by_site.py`, passing the matching CSV, run directory, `--head solar|wind`, and output path.

## Independent per-station ridge baseline

To check whether the result depends on the shared Transformer architecture, a small NumPy ridge-regression baseline was added. It fits one model per station and forecast lead. Features are generation at issue time and selected prior lags (1, 6, 13, 29 and 365 days), installed capacity known at issue time, and target-date calendar terms (annual sine/cosine and year). It selects regularization strength only on 2024 validation targets, fits only through 2023, and scores 2025 targets. It does not use weather. The script uses sparse lags, so its valid sample set differs from the Transformer’s complete 30-day windows; do not compare these RMSEs directly as an architecture head-to-head.

| Technology | Lead | Pooled ridge RMSE | Persistence RMSE | Skill vs persistence | 365-day RMSE | Skill vs 365-day | Stations beating persistence |
|---|---:|---:|---:|---:|---:|---:|---:|
| Solar | 1 day | 0.2493 | 0.2637 | +5.46% | 0.6697 | +62.77% | 7/10 |
| Solar | 7 days | 0.3358 | 0.3885 | +13.58% | 0.6733 | +50.13% | 9/10 |
| Wind | 1 day | 0.7369 | 0.7844 | +6.06% | 1.4558 | +49.38% | 5/5 |
| Wind | 7 days | 1.1975 | 1.5383 | +22.15% | 1.4550 | +17.70% | 5/5 |

RMSE remains MU/day. These results are useful as a simple, site-specific development baseline, not as evidence for ANRF benchmark success. They are based on one fixed year and modest station counts, and the physics-screened solar observations have known source anomalies. Per-station scores are in [solar](cea_ridge_solar_qc_per_station_2025.csv) and [wind](cea_ridge_wind_qc_per_station_2025.csv) CSVs.

Reproduce the baseline after preparing the public CEA data:

```bash
python3 scripts/evaluate_site_ridge_baseline.py \
  data/processed/india_cea_solar_stations_physics_qc.csv \
  --output research/results/cea_ridge_solar_qc_per_station_2025.csv
python3 scripts/evaluate_site_ridge_baseline.py \
  data/processed/india_cea_wind_stations_physics_qc.csv \
  --output research/results/cea_ridge_wind_qc_per_station_2025.csv
```

## Limits

These CEA-derived labels are daily, cover a selected ISGS subset, and have no matched weather or issued forecast. The models forecast recent generation patterns; they do not show weather-based renewable forecasting skill. This does not meet the Annexure's 5 km/15-minute weather-domain targets, and it does not compare against IFS or climatology. The official ANRF benchmark and its absolute thresholds remain separate. This pilot does show that public Indian plant-level daily labels are available and can support reproducible held-out studies without private site access.
