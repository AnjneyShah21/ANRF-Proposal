# Implementation status

Updated 2026-11-28. The software prototype now includes a working local dashboard, train/infer/evaluate path, public development data fetches, grid/financial simulations and network/FL components. It remains a research prototype and does not meet the national-scale ANRF Challenge 6 acceptance criteria. No ANRF approval, host, consortium, field deployment or funding is claimed. Public India daily generation data has now been prepared and evaluated; results and limitations are in `research/results/india_posoco_daily_renewables_2017_2022.md`. Raw/processed data and checkpoints remain git-ignored; code and result reports are committed.

A real NASA POWER Bengaluru hourly dataset and trained small checkpoint were used for the development experiment documented at [`research/results/nasa_power_bengaluru_2024.md`](research/results/nasa_power_bengaluru_2024.md). The CSV, sidecar and checkpoint are excluded from Git under `data/raw/` and `artifacts/`. This is an hourly single-point experiment, not an official ANRF dataset or benchmark; the small test-set model beats persistence for some variable/lead pairs and loses for others. No official performance success is claimed.

A public India renewable-generation pilot used POSOCO-reported daily solar and wind generation from Zenodo 7824872 (CC BY 4.0), 1,918 overlapping regional/national-aggregate records, and a chronological 70/15/15 split. Its compact model underperformed persistence at 1- and 7-day leads for both solar and wind. This is real Indian generation-label evidence, but not a 15-minute/plant-level weather-to-power benchmark. The download and preparation are reproducible using `python3 scripts/prepare_india_public_dataset.py`.

A stronger CEA-derived India Data Portal dataset adds all-India daily totals and station-level daily output with installed capacity. A fixed cohort of 10 solar and 5 wind stations was selected using records available only through 2024; every target lead in the test windows falls within 2025. Raw-source and physics-screened sensitivity runs are reported, with per-station metrics. The raw autoregressive model beats persistence for solar at 1/7 days and wind at 7 days, and slightly loses for wind at 1 day. A physics-based screen improves wind 1-day aggregate skill but also removes many solar samples due to source anomalies. Exact scores, source-quality flags and limits are in [`research/results/cea_station_daily_2025_holdout.md`](research/results/cea_station_daily_2025_holdout.md). These are output-only daily forecasts, without weather covariates.

An independent NumPy ridge baseline now fits station-specific daily models, choosing regularization on 2024 validation targets and holding 2025 out. On screened CEA data it beats persistence at 26/30 station/lead pairs; pooled RMSE skill versus persistence is 5.5%/13.6% for solar at 1/7 days and 6.1%/22.2% for wind. The sample windows differ from the Transformer, so the comparison is against persistence only. This remains a daily output-history pilot, not weather-to-power validation. Script and scores are in [`scripts/evaluate_site_ridge_baseline.py`](scripts/evaluate_site_ridge_baseline.py) and the linked CEA results report.

## Implemented and exercised

- Python package, CLI, FastAPI endpoints and responsive local dashboard. Dashboard calls live API for solar physical baseline and GARA; it accepts a recent feature window when a trained checkpoint is configured.
- Optional NASA POWER hourly point downloader with provenance/units/coordinate sidecar, `-999` missing-value handling, UTC timestamps, retry/timeout behavior and a hard 2024 date ceiling. Optional xarray NetCDF inspection and nearest-gridpoint extraction records variable units/coordinates without interpolation or imputation. NASA POWER is explicitly development-only and has parameter-dependent native spatial resolution.
- Leakage-conscious CSV training: regular-cadence validation, chronological 70/15/15 or caller-specified fixed train/validation/test target-date windows requiring all forecast leads to remain within the same split, training-only feature/target normalization, shared multitask model, MSE + quantile pinball training, point and 0.05–0.95 quantile outputs, per-variable/per-lead RMSE/MAE/skill against persistence and 365-day seasonal naive/coverage/interval width, checkpoint and manifest.
- CSV inference returns issue time and expected valid time; solar/wind outputs are clamped nonnegative. Power, wind turbine curve, energy integration and forecast metric utilities.
- GARA feasibility filters, per-candidate cost normalization, structured selection/fallback, API decision endpoint and dashboard controls. It is stateless, uses supplied costs, and is not yet connected to telemetry/model switching or a true cached forecast.
- Trusted node heartbeat registry, stale-node filtering, token-authenticated remote inference endpoint, bounded request size, request ID response check, retry helper and local-fallback helper. Remote service requires `ADAPTIVEGRID_NODE_TOKEN` and a trained `ADAPTIVEGRID_MODEL_DIR`.
- Optional Paho MQTT subscriber requiring TLS CA, broker credentials, input validation, stale message checks and bounded duplicate suppression. Client code is implemented; no broker/hardware was available for integration testing.
- Synchronous multi-client local FedAvg round runner and resource/forecast-queue-aware participant selector. This verifies compatible clients in one process; it is not a complete cross-site federated deployment.
- Microgrid battery balance simulator; config-driven DSM assessment that requires caller-verified, effective-dated, source-linked rules and produces per-interval/site/season files plus a separate-penalty/revenue SVG. There are no default tariff values, and there is no legal review or actual site assessment.
- ESP32 firmware sample and wiring/calibration guidance. Firmware is not compiled or run on a physical device; no mains/public-grid connections are supported.
- ANRF traceability, proposal, methodology, cards, configs, CI and tests.

## Automated verification

- `python3 -m pytest -q`: **20 passed** on the earlier prototype. After that run, the fixed multi-lead split logic was exercised end-to-end on four CEA 2025 train/validation/test runs (raw and physics-screened solar/wind) and the data preparation/per-station evaluation scripts were run. The unit suite has not been rerun after those additions.
- A real NASA POWER 2024 development run trained and emitted per-variable/per-lead scores, quantile metrics and a local checkpoint; detailed results are in `research/results/nasa_power_bengaluru_2024.md`. The run used a single point, 2024 only, 3 epochs and a persistence comparator. It is not an ANRF score or plant-power result.
- FastAPI was run under Uvicorn with the local checkpoint: `/health`, dashboard HTML/JS, `/models/status`, model-window forecast, authenticated heartbeat/list/inference succeeded; an unauthenticated `/nodes` request returned 401. Checkpoint-version matching was verified: mismatch returned 409, matching remote inference succeeded, unauthenticated node listing returned 401.
- MQTT broker, ESP32, Docker image, institutional GPU, an external node, cross-process FL, official score harness and live grid host have not been tested.

## Still requires external data, people, or field resources

| Area | Missing | What is needed |
|---|---|---|
| ANRF reference data and benchmark | ERA5/ERA5-Land, 100 station observations, Meteosat-9 IODC, IMERG Final V07, IFS/climatology, exact benchmark schedules/specification and absolute RMSE limits | Authorized ANRF benchmark package/access; keep 2025 set strictly evaluation-only |
| India-specific multimodal weather foundation model | Current compact temporal encoder has no spatial grids, satellite imagery, graph/station fusion, neural operator or national training | Official multimodal data, India domain specification, meteorology collaborators, GPU-as-a-Service/institutional compute and independent references |
| Solar/wind generation, rooftop/net load | Public CEA-derived data supplies daily generation and capacity for a selected subset of ISGS stations, used in a 2025 holdout pilot; no 15-minute plant telemetry, weather-matched forecast inputs, coordinates, rooftop output or load data are included | For finer resolution and weather-to-power validation, obtain suitable public or authorized operational records; full national plant coverage is still absent |
| Hardware | No physical ESP32 sensors, calibration certificate, PV rig, battery or host edge gateway | Lab equipment and a human operator to wire/calibrate safely; hardware test procedure |
| MQTT/offloading | No TLS broker or external node. App server itself is not an mTLS termination layer; remote service must be deployed behind TLS/restricted networking. | Broker hostname, TLS CA/certs and credentials; trusted node identities and security review |
| Federated learning | Round runner is in-process only, no federated network orchestration, secure aggregation, DP or poisoning defense | Separate authorized clients, secure transport/orchestration and privacy/security design |
| DSM | Generic config formula is supported, but no CERC/SERC rules have been entered or verified; rates/formula can be jurisdiction-specific | Site jurisdiction, applicable order/amendments/effective date, settlement data/schedules, tariff assumptions and legal/regulatory review |
| ANRF host/readiness | No REMC/SLDC/QCA/utility host, schema acceptance, 30-day readiness test, prospective year, 90-day stage 3 demonstration or operator acceptance | Authorized host/consortium and test data; institutional/operational approvals |
| Proposal consortium | No PI/Co-PI, eligible lead institution or translational partner is named | Human-confirmed qualified investigators and partner commitments; none are invented |
| Release | Official ANRF Open License is applied to project-authored files; no generated SBOM, verified complete upstream/data/model license inventory or release review | Resolve/lock dependencies, generate a complete SBOM, confirm contributor attribution and review data/model/firmware library terms |

## Exact continuation sequence

1. Place ANRF-provided benchmark files/specification in authorized storage and supply their variable/coordinate/issue-time contract; do not put restricted files in Git.
2. Apply the NetCDF reader to official supplied files, add GRIB/Zarr/issue-valid-time support as required, and build the official scoring harness; validate splits/cutoff with the benchmark owner.
3. Build gridded/satellite/station encoders and train progressive local → regional → national profiles on authorized compute; validate real resolution instead of interpolating coarse fields.
4. Get authorized plant/load histories and calibrate weather-to-power adapters; keep fixed-checkpoint scoring isolated from calibration/adaptive-policy experiments.
5. Connect calibrated lab sensors and TLS MQTT broker, test an actual remote node, then run cross-process FL clients; measure end-to-end latency, compute/network energy, dropout and privacy properties.
6. Have the relevant regulator/source and host validate DSM configuration; generate site reports only when real schedules/actuals exist.
7. Complete prospective and host stage tests with the same fixed checkpoint, then publish only eligible code/weights/data and a release SBOM.

No signup is needed for the NASA POWER development downloader. The blocking external input is the official ANRF dataset/specification package (or authorized portal access), actual renewable-site data, and a host/consortium; I cannot create those institutional permissions on your behalf.
