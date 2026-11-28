# CEA station-level daily generation: fixed 2025 holdout

**Classification:** public-data plant-level pilot with a fixed historical holdout. This is the strongest generation evaluation in the repository so far, but it is daily energy prediction from recent output and capacity, not weather-to-power forecasting, not a 15-minute benchmark, and not full ANRF validation.

## Public data

The [India Data Portal state-level export](https://www.indiadataportal.com/dataset/power/resource/f009766a-c8b1-4322-91dd-f13dd653b45b) and [ISGS station-level export](https://www.indiadataportal.com/dataset/power/resource/9eef0369-a0ed-42c5-890e-e1f2bce2f6cf) identify the Central Electricity Authority (CEA) as source and list the Open Data Commons Attribution License. The [CEA daily report](https://cea.nic.in/daily-renewable-generation-report/?lang=en) labels generation in net million units (MU). The station export includes state, station, technology, operational capacity (MW), and actual daily generation.

The preparation script downloads both public CSV exports. For the station experiment, it selected 10 solar and 5 wind stations that had observations for every report date from 2019-09-17 through 2024-12-31. This cohort is fixed using pre-test data only. It then keeps 2025 as the test period, reindexes those stations to daily calendar rows, and leaves dates without a source report missing. Training windows containing missing rows are skipped; values are not imputed. The solar and wind panels contain 22,980 and 11,490 rows respectively, including 2025 test records. Their SHA-256 hashes are `9022997537d95eb0805b177b6f49fcab4bed9fa6dc4af68bcce951065fa63f54` (solar) and `876ef260d889b4a57b3bdf4a3286275ecdbc92ad8ca46d27e0ab61e29ea11c66` (wind). The nationwide/state series is also prepared separately, with 2,498 national daily rows from 2019-10-30 to 2026-11-22.

The public CSVs and derived data are git-ignored. Rebuild them with:

```bash
python3 scripts/prepare_cea_public_data.py
```

## Forecast setup

Separate compact temporal models were fitted for solar and wind station panels. Inputs are the previous 30 daily records of generation and installed capacity; targets are daily station generation at 1-day and 7-day leads. Capacity is a known site attribute. There are no weather observations, weather forecasts, irradiance, wind-speed inputs, or plant coordinates in these experiments.

Target dates from 2019-09-17 through 2023-12-31 were used for training, 2024 for validation, and **2025-01-01 through 2025-12-31 for the fixed test set**. No 2025 targets were used for training or validation. The test contains 3,650 solar station-days (10 stations) and 1,825 wind station-days (5 stations). Configuration: 30-day lookback, hidden width 32, 5 epochs, batch size 128, seed 7. The baseline repeats the latest observed generation for every lead. Errors are MU/day, averaged across station-days; coverage is the empirical fraction inside the model's nominal 5th–95th percentile interval.

| Technology | Lead (days) | Model RMSE | Persistence RMSE | RMSE skill vs persistence | Model MAE | Bias | 5–95% coverage | Test station-days |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Solar | 1 | 0.3438 | 0.3917 | +12.21% | 0.1850 | -0.0258 | 86.1% | 3,650 |
| Solar | 7 | 0.4248 | 0.5086 | +16.47% | 0.2421 | -0.0231 | 83.2% | 3,650 |
| Wind | 1 | 0.7947 | 0.7872 | -0.95% | 0.5781 | -0.2493 | 94.4% | 1,825 |
| Wind | 7 | 1.2214 | 1.5379 | +20.58% | 0.9952 | +0.1108 | 91.2% | 1,825 |

The model beats persistence for solar at both leads and wind at seven days; it is marginally worse for wind at one day. The solar prediction intervals under-cover their nominal 90% level, so they are not calibrated. One year of holdout, 15 stations, a small recurrent dataset and one training seed are preliminary evidence only; they are not a broad statistical or operational validation.

Checkpoint SHA-256: solar `4e28706c1808e242feb2fcb2ed43dc0a9a1a9816436255f3b794ee71fafcb3bf`; wind `250249cf59d37fe64c3fc186e3f74092ca4627383be5488a3474ce95d5b4d15d`.

## Reproduction

```bash
python3 -m adaptivegrid.cli train-csv data/processed/india_cea_solar_stations_daily.csv \
  --features generation_mu_day,capacity_mw --solar-col generation_mu_day \
  --lookback 30 --leads 1,7 --epochs 5 --width 32 --batch-size 128 \
  --train-end 2023-12-31 --validation-end 2024-12-31 \
  --test-start 2025-01-01 --test-end 2025-12-31 \
  --output artifacts/cea_solar_only_2025

python3 -m adaptivegrid.cli train-csv data/processed/india_cea_wind_stations_daily.csv \
  --features generation_mu_day,capacity_mw --wind-col generation_mu_day \
  --lookback 30 --leads 1,7 --epochs 5 --width 32 --batch-size 128 \
  --train-end 2023-12-31 --validation-end 2024-12-31 \
  --test-start 2025-01-01 --test-end 2025-12-31 \
  --output artifacts/cea_wind_only_2025
```

The reports and ignored local run manifests record exact input hashes, split counts, checkpoint hashes and per-variable metrics.

## What this does not establish

These CEA-derived labels are daily, cover a selected ISGS subset, and have no matched weather or issued forecast. The models therefore forecast recent generation patterns; they do not show weather-based renewable forecasting skill. This does not meet the Annexure's 5 km/15-minute weather-domain targets, and it does not compare against IFS or climatology. The official ANRF benchmark and all absolute target thresholds remain separate. Still, it demonstrates that public Indian plant-level daily labels exist and support reproducible held-out experiments without private site access.
