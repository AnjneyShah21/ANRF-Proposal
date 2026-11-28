# AdaptiveGrid AI

**AdaptiveGrid AI: An India-Specific Multimodal Weather Foundation Model with Uncertainty-Aware Renewable Energy Forecasting, Federated Edge Intelligence and Grid Integration**

A research software prototype for the ANRF AISE Category B Challenge 6. It is not an ANRF-approved project, operational forecast service, grid controller, or nationally validated model. The local repository contains functional software components and a trainable model architecture scaffold; it contains no weather dataset, trained checkpoint, measured forecasting result, hardware readings, host integration or financial-savings evidence.

## What works today

- Python package, CLI and FastAPI service.
- CSV ingestion with timestamp/site validation and source provenance.
- Shared temporal Transformer encoder with weather, solar, wind and net-load heads; point and monotonically ordered quantile outputs.
- PV irradiance/temperature and turbine-curve physical baselines; energy integration with real timestamps.
- GARA candidate selection with feasibility constraints, score trace and explicit fallback.
- Weighted FedAvg tensor aggregation for compatible models.
- Microgrid/battery simulation and configurable DSM arithmetic.
- Edge telemetry validation and electrical power calculation.
- ESP32/MQTT firmware example; hardware connection remains untested.
- Traceability, proposal, methodology, model/data cards and test suite.

The model is **not pretrained** and does not yet encode grids, satellite imagery or spatial fields. The DSM calculator accepts configured values; it does not encode current law. The API provides simulated advisory results only.

## Install and run

Python 3.11+ is required. CPU execution is supported for the compact model; GPU training for national coverage requires institutional compute and official datasets.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m pytest
```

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

Build the API image with `docker build -t adaptivegrid-ai .`; run it on loopback using the command in `deployment/README.md`. Docker/MQTT behavior has not been exercised in this environment.

## Publish

This workspace began empty and was not a local checkout. The target URL returned no refs via unauthenticated `git ls-remote` (consistent with an empty repository), but write access/authentication is not established. Once credentials are configured and the repository is confirmed empty/authorized:

```bash
git init -b main
git add .
git commit -m "Build AdaptiveGrid renewable forecasting research prototype"
git remote add origin https://github.com/AnjneyShah21/ANRF-Proposal.git
git push -u origin main
```

If the remote has since received commits, clone/fetch it and integrate without force-pushing. Do not add datasets, credentials or large checkpoints to Git. This workspace was not uploaded as part of this run.
