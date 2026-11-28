# AdaptiveGrid AI

**AdaptiveGrid AI: An India-Specific Multimodal Weather Foundation Model with Uncertainty-Aware Renewable Energy Forecasting, Federated Edge Intelligence and Grid Integration**

A research software prototype for the ANRF AISE Category B Challenge 6. It is not an ANRF-approved project, operational forecast service, grid controller, or nationally validated model. The Git repository does not bundle raw datasets or model checkpoints. Public datasets support Bengaluru weather development and held-out Indian renewable-generation pilots. The fixed 2025 CEA station pilot includes Transformer, LSTM, one-dimensional CNN, Random Forest and ridge baselines, plus persistence, raw/screened sensitivity runs and per-station scores. These daily output-history experiments have no weather inputs and are not the ANRF benchmark. There are no ANRF score-harness results, hardware readings, host integration or financial-savings evidence. See the [CEA pilot](research/results/cea_station_daily_2025_holdout.md) and [GARA candidate comparison](research/results/gara_model_candidates_2025.md).

## What works today

- Python package, CLI, FastAPI service and responsive dashboard.
- CSV ingestion, an optional NASA POWER hourly point downloader for development, and source/time/units provenance.
- Shared temporal Transformer encoder, trainable from eligible user CSVs, with weather/solar/wind/net-load heads, point and monotone quantile outputs; chronological train/validation/test metrics by variable and lead.
- PV irradiance/temperature and turbine-curve physical baselines; energy integration with real timestamps.
- GARA adaptive forecast selection: considers any compatible, trained Transformer, LSTM, 1D CNN and Random Forest artifact, plus persistence. It checks feature/lead compatibility and hashes, uses 2024 validation scores, and returns its decision trace. Resource cost profiles are estimates, not device measurements, so GARA remains a research demo rather than an operating policy.
- Synchronous multi-client local FedAvg rounds and a resource-aware participation heuristic.
- Microgrid/battery simulation and configurable DSM arithmetic.
- Edge telemetry validation, trusted node registry, bearer-token remote inference, retry/fallback helper, optional TLS MQTT subscriber, and electrical power calculation.
- ESP32/MQTT firmware example; hardware connection remains untested.
- Traceability, proposal, methodology, model/data cards and test suite.

The committed model is **not pretrained**; the locally trained demonstration checkpoint is git-ignored. The model does not yet encode grids, satellite imagery or spatial fields. The DSM calculator accepts configured values; it does not encode current law. The API provides simulated advisory results only.

## Install and run

Python 3.11+ is required. CPU execution is supported for the compact model; GPU training for national coverage requires institutional compute and official datasets.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m pytest
```

Install Random Forest support for the GARA model comparison with `python -m pip install -e '.[classical]'`.

Run a physical PV baseline (these are calculation inputs, not observed data):

```bash
adaptivegrid solar-baseline --ghi 700 --temp 30 --capacity-kw 5
```

Run API:

```bash
uvicorn adaptivegrid.api.app:app --host 127.0.0.1 --port 8000
```

Interactive API docs are at `http://127.0.0.1:8000/docs`. Example request:

```bash
curl -X POST http://127.0.0.1:8000/forecast/solar \
  -H 'content-type: application/json' \
  -d '{"ghi_w_m2":700,"ambient_c":30,"capacity_kw":5}'
```

Input CSV minimally requires `timestamp` (ISO-8601) and `site_id`. Add source, units, quality, issue time, valid time and feature columns in a documented schema before research use. The ingestion helper does not fetch data or silently fill missing values.

## Data and benchmark discipline

The Annexure specifies development references for 2020–2024 and 2025 evaluation, including ERA5-Land/ERA5, 100 surface stations, Meteosat-9 IODC, IMERG Final V07, with IFS and climatology. No such files are bundled; obtain them through ANRF and honor access/licensing. Training, calibration and selection data must be available by 2024-12-31; 2025 is held out for fixed-checkpoint historical evaluation. The acceptance target is at least 10% lower RMSE than each baseline separately in every mandatory reference-variable-lead combination, plus absolute thresholds defined by the Benchmark Specification. Those limits are not reproduced here because they are not in the Annexure text.

See [ANRF_REQUIREMENTS.md](ANRF_REQUIREMENTS.md) for an Annexure-to-code traceability matrix and a separate list of user-requested additions. See [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md) for precise evidence and outstanding resources.

Public-data pilot results are documented in [`research/results/india_posoco_daily_renewables_2017_2022.md`](research/results/india_posoco_daily_renewables_2017_2022.md). Rebuild the joined source data with `python3 scripts/prepare_india_public_dataset.py`; the source is [Zenodo record 7824872](https://zenodo.org/records/7824872), CC BY 4.0. This gives us real Indian daily solar/wind generation labels, but no fine-resolution plant data or NWP covariates.

The additional [CEA station-level 2025 holdout report](research/results/cea_station_daily_2025_holdout.md) uses public CEA daily station records, with station selection/training/validation fixed before the test year. Rebuild national and station CSVs with `python3 scripts/prepare_cea_public_data.py`. The training CLI accepts explicit `--train-end`, `--validation-end`, `--test-start` and `--test-end` dates for fixed temporal test windows.

## Hardware and MQTT

See `firmware/esp32/README.md`. The demonstration is low-voltage only. Calibrated irradiance and temperature observations inform local forecasting; voltage/current verify generation; processor energy and network state are separate GARA context. An LDR is not a calibrated W/m² sensor. Firmware has not been compiled or tested against hardware. No unauthenticated/public MQTT broker configuration is included.

## Research records

- [Proposal draft](research/proposal/ANRF_RESEARCH_PROPOSAL.md)
- [Methodology](RESEARCH_METHODOLOGY.md)
- [Model card](MODEL_CARD.md)
- [Data card](DATA_CARD.md)
- [Initial literature map](research/LITERATURE_REVIEW.md)

The proposal includes placeholders; it does not invent PIs, institutions, consortium members or host commitments. The literature list is an initial map, not a completed systematic review or novelty claim.

## Docker

Run the API on loopback with Compose using `docker compose up --build`; optional model artifacts are mounted read-only from `MODEL_ARTIFACTS_HOST_DIR`. The Docker image is package-built and includes dashboard assets, but container/Compose runtime has not been exercised because Docker is unavailable in this environment. See [deployment notes](deployment/README.md).

## Publish

The project is maintained in [AnjneyShah21/ANRF-Proposal](https://github.com/AnjneyShah21/ANRF-Proposal). Do not force-push. Raw data, credentials and model artifacts are Git-ignored. The latest verified commit is recorded in the workspace status and can be checked with `git rev-parse HEAD` and `git ls-remote origin refs/heads/main`.

## Optional real development data and model training

NASA POWER is provided only as an optional development source. The hourly point service returns parameter-dependent native-resolution records; it is **not** a substitute for ANRF's specified reference files and does not establish 5 km or quarter-hourly capability. The downloader rejects dates after 2024 to keep the official 2025 evaluation year out of this workflow. It records requested/API coordinates, units, timestamps, retrieval time and a source sidecar. This public API worked without credentials for the included run; no signup is needed for this development path. NASA documents its [hourly service](https://power.larc.nasa.gov/docs/services/api/temporal/hourly/) and [temporal formats/time standards](https://power.larc.nasa.gov/docs/services/api/temporal/).

Download hourly Bengaluru data:

```bash
python3 -m adaptivegrid.cli download-nasa-year --year 2024 --latitude 12.9716 --longitude 77.5946 --site-id bengaluru_dev --output-dir data/raw
```

Train from a timestamped CSV using your declared weather features (the compact model predicts those same variables plus optional generation/load columns):

```bash
python3 -m adaptivegrid.cli train-csv data/raw/nasa_power_bengaluru_dev_2024.csv \\
  --features T2M,RH2M,WS10M,ALLSKY_SFC_SW_DWN,PRECTOTCORR \\
  --output artifacts/nasa-power-bengaluru-2024 --lookback 24 --leads 1,6,24 \\
  --epochs 3 --width 16 --threads 1 --batch-size 128
python3 -m adaptivegrid.cli predict-csv data/raw/nasa_power_bengaluru_dev_2024.csv \\
  --model-dir artifacts/nasa-power-bengaluru-2024
```

The trainer requires regular timestamps shared across sites, uses chronological 70/15/15 train/validation/test windows, fits scalers on training data only, trains point and quantile losses, and reports per-variable/per-lead scores against persistence. It writes a checkpoint and `run.json`; both data and artifacts are ignored by Git. The sample results and their limits are documented in [the local development experiment](research/results/nasa_power_bengaluru_2024.md). It is not evidence of Challenge 6 acceptance.

Configure the public CEA solar checkpoint for the live GARA demonstration. Rebuild the ignored local data/checkpoint first if they are not present:

```bash
python3 scripts/prepare_cea_public_data.py
python3 -m adaptivegrid.cli train-csv data/processed/india_cea_solar_stations_physics_qc.csv \
  --features generation_mu_day,capacity_mw --solar-col generation_mu_day \
  --lookback 30 --leads 1,7 --epochs 5 --width 32 --batch-size 128 \
  --train-end 2023-12-31 --validation-end 2024-12-31 \
  --test-start 2025-01-01 --test-end 2025-12-31 \
  --output artifacts/cea_solar_qc_2025
export ADAPTIVEGRID_MODEL_DIR="$PWD/artifacts/cea_solar_qc_2025"
python -m pip install -e '.[classical]'
python3 scripts/train_candidate_models.py data/processed/india_cea_solar_stations_physics_qc.csv \
  --features generation_mu_day,capacity_mw --target generation_mu_day \
  --head solar --lookback 30 --leads 1,7 --epochs 5 --width 32 \
  --batch-size 128 --trees 100 --output artifacts/cea_solar_candidates_2025
export ADAPTIVEGRID_CANDIDATE_DIR="$PWD/artifacts/cea_solar_candidates_2025"
export ADAPTIVEGRID_DEMO_CSV="$PWD/data/processed/india_cea_solar_stations_physics_qc.csv"
uvicorn adaptivegrid.api.app:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/dashboard/`. The GARA panel accepts a recent numeric feature window and selects among compatible trained models plus persistence. It only offers models whose input features, lookback, target and lead match the request; when alternative artifacts are absent or invalid, it uses whichever verified candidates remain. The “Load local public example” button fills a window from `ADAPTIVEGRID_DEMO_CSV`. `POST /forecast/adaptive/window` runs the selected model and returns the decision trace. GARA reads model error estimates from 2024 validation scores; its uncertainty input and local compute costs are still prototype assumptions, not calibrated estimates. The current solar candidate results and split protocol are documented in [the comparison report](research/results/gara_model_candidates_2025.md). The app is intended for local development. A deployment must put the API behind TLS, restrict access, manage tokens as secrets, and complete a security review before connecting nodes. Remote requests must include the expected checkpoint SHA-256 as `model_version`; the service rejects mismatched checkpoints.

## Optional gridded NetCDF ingestion

Install the extra with `python -m pip install -e '.[weather]'`. Inspect file coordinates/variables and then extract a nearest source grid cell (no interpolation):

```bash
adaptivegrid netcdf-inspect /path/to/weather.nc
adaptivegrid netcdf-extract /path/to/weather.nc --site-id site-a --latitude 12.9 --longitude 77.6 --variables temperature=T2M,ghi=GHI --output data/raw/site-a.csv
```

The variable map must use exact names from the file. Source units and selected grid coordinates are recorded in a sidecar; missing values are preserved. The adapter rejects extra dimensions and curvilinear grids instead of guessing selections. It does not yet decode GRIB/IFS forecast issue schedules or perform spatial regridding/downscaling.

## Optional MQTT client

Install the extra with `python -m pip install -e '.[mqtt]'`. `adaptivegrid.edge.mqtt_gateway.run_gateway` reads `ADAPTIVEGRID_MQTT_HOST`, `ADAPTIVEGRID_MQTT_USERNAME`, `ADAPTIVEGRID_MQTT_PASSWORD`, `ADAPTIVEGRID_MQTT_CA`, and optional port/topic variables. It requires TLS CA configuration and validates schema, age and duplicates. No broker connection was available for testing here.

## Configurable DSM assessment

`adaptivegrid dsm-assess settlement.csv --rules verified-rules.json --output artifacts/dsm` writes interval/site/season summaries and an SVG impact chart. There are **no default tariff values**. The tool refuses to run until a caller marks a source-linked rule file verified. It implements the specific whole-deviation MWh × configured band-rate method represented by that file; it does not automatically encode every CERC/SERC rule or establish legal correctness. Verify the site jurisdiction, order/version, effective dates, deviation basis, rate units, exemptions and formula against the official regulation before interpreting results. It keeps estimated shortfall revenue separate from deviation charges and labels it as an estimate.

## License and release inventory

New project code and documentation use the ANRF Open License in [LICENSE](LICENSE). External data/models/dependencies retain their own terms. The direct dependency snapshot and remaining SBOM review are tracked in [DEPENDENCY_LICENSES.md](DEPENDENCY_LICENSES.md).
