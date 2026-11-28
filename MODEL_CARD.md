# Model card: AdaptiveGrid shared weather research architecture

- **Type:** Trainable compact temporal Transformer prototype with one shared encoder and weather, solar, wind and net-load heads.
- **Intended use:** Architecture experiments and software compatibility checks on appropriately licensed, issue-time-safe tabular/site time series.
- **Not intended for:** Operational dispatch, grid control, national weather advisories, or claims of benchmark performance.
- **Weights:** No checkpoint is shipped in Git. A small local checkpoint was trained on NASA POWER Bengaluru 2024 hourly data for a development-only experiment; see `research/results/nasa_power_bengaluru_2024.md`. This does not make the model pretrained or nationally validated.
- **Inputs:** `[batch, time, variables]` tensor; finite-value mask is constructed by default. Variable ordering, units and normalization must be fixed externally and documented.
- **Outputs:** Point predictions and monotone quantiles at configurable horizon count; configurable quantile list defaults to 0.05–0.95 endpoints plus intermediate quantiles.
- **Known limitations:** No spatial grid encoder, satellite imagery encoder, terrain embedding, physical loss, calibration, data loader for official formats, or domain validation. A quantile head being ordered does not establish empirical calibration.
- **Evaluation:** One local single-site hourly experiment is reported for transparency, including mixed outcomes versus persistence. Full evaluation needs frozen temporal splits, issue-time controls, per-variable/location/lead/season metrics and untouched held-out locations. Quantile coverage is reported but calibration is not established.
- **Ethics/safety:** Forecasts are advisory research outputs. Human operators and validated engineering systems remain responsible for decisions.

## GARA candidate forecasters

GARA can compare compatible local artifacts for the shared Transformer, LSTM, 1D CNN and Random Forest, plus persistence. The LSTM/CNN/Random Forest are compact reference models trained by `scripts/train_candidate_models.py` on fixed chronological splits; the API verifies artifact hashes and feature/lookback/target/lead compatibility before offering a candidate. Their current public-data solar comparison uses daily output history and is documented in `research/results/gara_model_candidates_2025.md`. The candidate set is not a pretrained model bundle, and model selection does not establish operational reliability. Risk inputs and compute-cost profiles require calibration and hardware measurement.
