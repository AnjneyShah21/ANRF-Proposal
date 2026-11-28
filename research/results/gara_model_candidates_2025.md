# GARA candidate model comparison: screened CEA solar pilot

**Scope:** development experiment for one fixed cohort of 10 CEA-derived solar stations. The target is daily generation (MU/day), using the previous 30 days of generation and capacity. There are no weather inputs. This is not weather-to-power validation or an ANRF benchmark.

## Protocol

The input is the physics-screened public CEA panel. All models use the same complete 30-day windows, forecast leads (1 and 7 days), station cohort, and fixed target-date splits: train through 2023-12-31, select/score on validation in 2024, and evaluate once on the 2025 holdout. Normalization is fit only on training examples. The model choice policy can read the 2024 validation scores; the 2025 scores below are reported for comparison only and must not be used to tune GARA.

The candidate set is a compact shared Transformer, LSTM, one-dimensional CNN, Random Forest, and persistence. LSTM/CNN/Random Forest outputs are point forecasts; the Transformer also emits quantiles. The Random Forest implementation requires the optional `classical` extra. Saved artifacts are local and git-ignored; the result table is committed in [gara_candidate_solar_2025.csv](gara_candidate_solar_2025.csv).

## Results

| Model | 1-day 2024 validation RMSE | 1-day 2025 test RMSE | 7-day 2024 validation RMSE | 7-day 2025 test RMSE |
|---|---:|---:|---:|---:|
| Transformer | 0.3504 | 0.2423 | 0.4959 | 0.3264 |
| LSTM | 0.3804 | 0.2584 | 0.4905 | 0.3267 |
| 1D CNN | 0.4315 | 0.3089 | 0.4680 | 0.3281 |
| Random Forest | 0.3279 | 0.2467 | 0.5311 | 0.3392 |
| Persistence | **0.3149** | 0.2630 | 0.4803 | 0.3893 |

RMSE is in MU/day. There are 3,071 test windows per lead. On validation, persistence was best for 1 day and the 1D CNN was marginally best for 7 days. On the untouched 2025 holdout, the Transformer scored best at both leads; Random Forest and LSTM were competitive at 1 day, while persistence was weaker at 7 days. The change in rankings illustrates why GARA uses validation results rather than selecting a model from the test year. A single cohort/year is not enough to establish robust model rankings.

## GARA behavior

The adaptive endpoint offers only hash-verified model artifacts whose features, lookback, head and lead match the submitted window. It compares validation RMSE scaled by the training-target standard deviation and illustrative local energy/latency/memory costs. The user's uncertainty and grid-risk inputs increase the weight on forecast error; when those inputs are low, low-cost candidates are favored. Model cost numbers are prototype estimates, not hardware measurements. The selector is a research demonstration and needs calibrated risk and measured device profiles before operational use.

Rebuild the candidate artifacts:

```bash
python3 -m pip install -e '.[classical]'
python3 scripts/train_candidate_models.py \
  data/processed/india_cea_solar_stations_physics_qc.csv \
  --features generation_mu_day,capacity_mw --target generation_mu_day \
  --head solar --lookback 30 --leads 1,7 --epochs 5 --width 32 \
  --batch-size 128 --trees 100 --output artifacts/cea_solar_candidates_2025
```

To make them available to the API, set `ADAPTIVEGRID_CANDIDATE_DIR` to that output folder along with the matching Transformer checkpoint and input CSV. The API verifies hashes before advertising or loading an artifact.
