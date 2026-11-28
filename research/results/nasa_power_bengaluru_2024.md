# Hourly Bengaluru development experiment

**Classification:** development-only result; not the ANRF national benchmark, not an operational forecast, and not a 5 km / 15-minute evaluation.

## Data

Downloaded from NASA POWER's [Hourly Point API](https://power.larc.nasa.gov/docs/services/api/temporal/hourly/) on `2026-11-28T11:32:43.637785+00:00`. API time standard was UTC. Requested Bengaluru point: 12.9716, 77.5946; returned API point: 12.972, 77.595 (elevation 841.72 m). The service reports parameter-dependent native source resolution; this experiment makes no fine-grid resolution claim. The hourly point API is distinct from ANRF-provided ERA5/ERA5-Land, 100-station, Meteosat-9 IODC, IMERG Final V07, IFS and climatology benchmark assets.

The data file contained 8,784 hourly records for valid times from 2024-01-01 00:00 UTC through 2024-12-31 23:00 UTC, with no missing values in the five requested variables. API metadata/source units are in the ignored local sidecar `data/raw/nasa_power_bengaluru_dev_2024.metadata.json`; raw data and checkpoint are excluded from Git. `ALLSKY_SFC_SW_DWN` is Wh/m², `T2M` is °C, `RH2M` is %, `WS10M` is m/s at 10 m, and `PRECTOTCORR` is mm/hour. Cloud cover and site generation are not present.

Input CSV SHA-256: `f1e5bf562d5f33aa1f0026bcde4a702e43339c7cd168ac1d6c4764bf007ba842`. Checkpoint SHA-256: `1093cc83657eb720b5661e5458db39ab752619e153a05e2ab30515446442e7a6` (checkpoint itself is local/git-ignored). Environment: Python 3.14.4, PyTorch 2.14.1+cu130, NumPy 2.5.4, pandas 3.1.0, CPU. This copy was retrieved in 2026 and is a NASA POWER analysis product; its availability by the Annexure's data cutoff has not been verified, so this is not claimed to satisfy benchmark data rules.

## Experiment

Compact shared temporal Transformer: 24-hour lookback, width 16, 3 epochs, batch size 128, seed 7; forecast leads 1, 6 and 24 hours. Chronological windows: 6,116 train, 1,310 validation, 1,311 test. Train-target end `2024-09-13T18:00:00+00:00`, validation end `2024-11-07T08:00:00+00:00`, test begins `2024-11-07T09:00:00+00:00`. Feature and target scaling used training windows only. Training loss combined point MSE with quantile pinball loss.

The comparator is persistence: repeat the latest issue-time observation at every forecast lead. RMSE/MAE/bias use native variable units. Skill is versus persistence for this data only. Coverage is the raw 0.05–0.95 interval (nominal 90%); it is not a calibration claim. Obvious physical support constraints are applied after inverse scaling: wind speed, GHI and precipitation are nonnegative; relative humidity is in [0, 100].

| Variable | Lead (h) | Model RMSE | Persistence RMSE | RMSE skill vs persistence | Bias | 5–95% coverage |
|---|---:|---:|---:|---:|---:|---:|
| T2M (C) | 1 | 1.2832 | 1.0760 | -19.3% | +0.6793 | 1.000 |
| T2M (C) | 6 | 3.3468 | 5.0588 | +33.8% | +1.8395 | 0.944 |
| T2M (C) | 24 | 1.4380 | 1.1637 | -23.6% | +0.6766 | 0.982 |
| RH2M (%) | 1 | 5.4916 | 5.2066 | -5.5% | -3.2993 | 0.998 |
| RH2M (%) | 6 | 13.9347 | 23.3862 | +40.4% | -8.9038 | 0.941 |
| RH2M (%) | 24 | 7.0235 | 6.0191 | -16.7% | -2.6819 | 0.988 |
| WS10M (m/s) | 1 | 0.5982 | 0.4211 | -42.1% | +0.3193 | 1.000 |
| WS10M (m/s) | 6 | 1.2552 | 1.4257 | +12.0% | +0.6645 | 0.934 |
| WS10M (m/s) | 24 | 1.2333 | 0.9815 | -25.7% | +0.7905 | 0.947 |
| ALLSKY_SFC_SW_DWN (Wh/m^2) | 1 | 61.5880 | 84.3494 | +27.0% | +27.2291 | 0.998 |
| ALLSKY_SFC_SW_DWN (Wh/m^2) | 6 | 166.2502 | 359.9176 | +53.8% | +75.1247 | 0.992 |
| ALLSKY_SFC_SW_DWN (Wh/m^2) | 24 | 100.7650 | 88.3976 | -14.0% | -18.0859 | 0.982 |
| PRECTOTCORR (mm/hour) | 1 | 0.2796 | 0.2349 | -19.0% | -0.0337 | 0.989 |
| PRECTOTCORR (mm/hour) | 6 | 0.3797 | 0.4391 | +13.5% | +0.0157 | 0.969 |
| PRECTOTCORR (mm/hour) | 24 | 0.4171 | 0.4952 | +15.8% | +0.0385 | 0.952 |

## Interpretation and limits

The model improves over persistence at some variable/lead combinations and loses at others. Interval coverage is generally above nominal 90%, indicating wide/raw intervals; quantiles are not calibrated. Results are from one point, one calendar year, one initialization/seed, hourly data and rolling issue times. They do not validate spatial transfer, monsoon/extreme-event reliability, 15-minute updates, solar/wind plant power, net load, transfer to another region, host integration or economic impact. No IFS/climatology comparison or official acceptance criterion was run.

## Reproduction

```bash
python3 -m adaptivegrid.cli download-nasa-year --year 2024 --latitude 12.9716 --longitude 77.5946 --site-id bengaluru_dev --output-dir data/raw
python3 -m adaptivegrid.cli train-csv data/raw/nasa_power_bengaluru_dev_2024.csv --features T2M,RH2M,WS10M,ALLSKY_SFC_SW_DWN,PRECTOTCORR --output artifacts/nasa-power-bengaluru-2024 --lookback 24 --leads 1,6,24 --epochs 3 --width 16 --threads 1 --batch-size 128
python3 -m adaptivegrid.cli predict-csv data/raw/nasa_power_bengaluru_dev_2024.csv --model-dir artifacts/nasa-power-bengaluru-2024
```

The data request is optional and requires an internet connection; no signup is needed for this development source. The downloader blocks 2025+ to avoid accidental use of the official evaluation year. NASA POWER does not substitute for ANRF references/baselines.
