# India reported renewable generation: daily pilot

**Classification:** real India renewable-generation pilot using public reported data. It is a preliminary development evaluation, not the ANRF benchmark, not an operational forecast, and not a 15-minute or plant-level result.

## Data and preparation

The source is Hunt and Bloomfield's [Historical and modelled renewable energy production for India](https://zenodo.org/records/7824872), DOI [10.5281/zenodo.7824872](https://doi.org/10.5281/zenodo.7824872), licensed CC BY 4.0. The authors provide daily POSOCO-reported solar and wind generation in million units (MU), split across five Indian grid regions. Solar covers 2017-08-01 through 2022-10-31; wind starts earlier, and the joint solar/wind experiment uses the overlap. After an exact-date inner join there are 1,918 daily rows, from 2017-08-01 to 2022-10-31. No values are imputed or resampled.

Reproduce the download and canonical joined CSV with:

```bash
python3 scripts/prepare_india_public_dataset.py
python3 -m adaptivegrid.cli train-csv data/processed/india_posoco_daily.csv \
  --features solar_nr_mu_day,solar_wr_mu_day,solar_sr_mu_day,solar_er_mu_day,solar_ner_mu_day,wind_nr_mu_day,wind_wr_mu_day,wind_sr_mu_day,wind_er_mu_day,wind_ner_mu_day \
  --solar-col solar_total_mu_day --wind-col wind_total_mu_day \
  --lookback 30 --leads 1,7 --epochs 20 --width 32 --batch-size 128 \
  --output artifacts/india_posoco_daily
```

The raw and processed data and checkpoint stay out of Git. The prepared CSV SHA-256 for this run is `b32509e459502cf4a2547ba319d23cbf15d8880014ff5b4b6461b2f2d6e52532`.

## Experiment and results

A compact temporal Transformer was trained on the first 70% of chronological target windows, selected/evaluated on later 15%/15% windows. The test period begins 2022-01-23 and ends 2022-10-31; it contains 282 target samples. The model uses the preceding 30 days of regional solar and wind values to forecast all-India daily solar and wind totals at 1- and 7-day leads. The comparator repeats the last observed total (persistence). Errors are in MU/day.

| Target | Lead (days) | Model RMSE | Persistence RMSE | RMSE skill vs persistence | Model bias | 5–95% interval coverage |
|---|---:|---:|---:|---:|---:|---:|
| Solar total | 1 | 53.06 | 15.89 | -233.8% | -48.87 | 26.6% |
| Solar total | 7 | 58.59 | 24.88 | -135.5% | -53.79 | 58.5% |
| Wind total | 1 | 101.45 | 49.18 | -106.3% | -56.82 | 67.7% |
| Wind total | 7 | 163.77 | 104.29 | -57.0% | -110.74 | 62.8% |

The learned model loses to persistence at all four target/lead combinations and has a strong negative bias in the held-out period. Do not present this as a successful forecasting result. The train/test period crosses rapid changes in installed capacity and reported generation; the model has no weather forecasts or explicit capacity features, and its uncertainty intervals are not calibrated. The result is useful evidence that this small architecture and input set are inadequate as-is.

## Limits and relationship to ANRF

This source is valuable because it supplies actual Indian renewable output labels, but it is daily regional energy aggregation. It does not provide plant-level SCADA, quarter-hour targets, 5 km reference weather, forecast-issued NWP inputs, or the Annexure's official benchmark specification/2025 evaluation data. Its final year is 2022, so it cannot independently establish present-day operational performance. This experiment therefore complements the separate hourly NASA POWER weather-development run; it does not satisfy or replace the ANRF benchmark. Weather-to-power modeling, proper capacity-aware baselines, resolution requirements, and official threshold comparisons remain to be addressed with suitable inputs.
