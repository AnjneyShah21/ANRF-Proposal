# Model card: AdaptiveGrid shared weather research architecture

- **Type:** Trainable compact temporal Transformer prototype with one shared encoder and weather, solar, wind and net-load heads.
- **Intended use:** Architecture experiments and software compatibility checks on appropriately licensed, issue-time-safe tabular/site time series.
- **Not intended for:** Operational dispatch, grid control, national weather advisories, or claims of benchmark performance.
- **Weights:** None shipped. Not pretrained. No result is asserted.
- **Inputs:** `[batch, time, variables]` tensor; finite-value mask is constructed by default. Variable ordering, units and normalization must be fixed externally and documented.
- **Outputs:** Point predictions and monotone quantiles at configurable horizon count; configurable quantile list defaults to 0.05–0.95 endpoints plus intermediate quantiles.
- **Known limitations:** No spatial grid encoder, satellite imagery encoder, terrain embedding, physical loss, calibration, data loader for official formats, or domain validation. A quantile head being ordered does not establish empirical calibration.
- **Evaluation:** Use frozen temporal splits, issue-time controls, per-variable/location/lead/season metrics and untouched held-out locations where possible.
- **Ethics/safety:** Forecasts are advisory research outputs. Human operators and validated engineering systems remain responsible for decisions.
