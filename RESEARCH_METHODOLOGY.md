# Research methodology and reproducibility

## Data contract

Every observation/forecast record must retain site or grid identity, source/version, units, observation or forecast issue time, valid time, quality flag and any transformation. Features available at issue time only may enter a forecast. Fit normalization and calibration on training/validation splits only. Keep held-out time periods and locations untouched. Record checksums and split manifests.

## Model family

Use persistence and climatology as simple references, IFS where officially provided, then the shared weather encoder and downstream physical/learned heads. Treat this code's Transformer as an experiment scaffold; demonstrate transfer across variables, horizons, and locations before using the foundation-model label for a trained artifact. Solar and wind power outputs are constrained by site capacity and operating assumptions. Ground-level wind is not hub-height wind without a documented validated extrapolation.

## Probabilistic scoring

Report MAE, RMSE, bias, pinball loss by quantile, interval coverage/width, and CRPS where a valid distribution estimate exists. Score separately by issue-time lead, season, region and challenging weather. Quantile ordering is enforced in the prototype, but calibration must be measured on held-out data.

## Adaptive inference (GARA)

Normalize energy, latency, communication, forecast-risk, grid-risk and switching cost using measured scales before selecting weights. Enforce memory, deadline, reliability and node availability constraints first. Log all candidate estimates and decision inputs. Never use future truth at inference. Evaluate fixed model performance independently from policy decisions; freeze permitted policies for official evaluation.

## Federated experiments

Begin with partitioned, labeled development data and compatible model tensors. Compare independent local training, centralized reference where permitted, FedAvg, and resource-aware participation. Report per-site/global quality, calibration, communication, compute/energy and dropouts. Raw data remaining local is not a privacy guarantee. Benchmark checkpoint runs remain isolated.

## Grid and finance

Compute net load as demand less renewable output; simulate battery efficiencies and SOC in time-consistent units. No control signals are sent to a live grid. DSM rates and bands are external versioned inputs tied to jurisdiction and effective date. Keep deviation charges distinct from lost energy revenue.

## Reproducibility manifest

For each experiment archive source revision, code hash, Python/dependency lock, dataset version/checksums, split IDs, config, seeds, hardware, training logs, checkpoint hash, scoring version and output files. Exclude sensitive data and large checkpoints from Git; use approved artifact storage.

## Engineering boundaries in the current prototype

The current GARA function normalizes nonnegative cost fields against the largest feasible candidate value per field and applies configurable weights. It makes one stateless choice per request; it does not yet implement hysteresis, dwell-time/cooldown, model-switching cost calibration, workload queuing, or automatic dispatch into the selected local/remote model. The dashboard uses user-entered estimates. Do not interpret it as a field policy until measured hardware/network features and a frozen decision policy are connected.

The node API uses bearer-token authentication and exact checkpoint SHA-256 matching. TLS is expected from a controlled reverse proxy/service mesh; the prototype API process does not provide mTLS, token rotation, rate limiting, audit retention, durable queues or a complete site identity system. Keep it on loopback/trusted networks until those controls exist.

The local FL trainer clones and aggregates compatible PyTorch models in one process. The client selector uses advertised energy/CPU/RAM/connectivity values as heuristics; it does not independently measure energy and does not move private data through a network protocol. No differential privacy, secure aggregation or formal privacy claim is implemented.

The DSM calculator encodes only the caller-configured `whole_deviation_rate` formula. It rejects unsupported methods and unverified rulesets rather than selecting a tariff. A ruleset flag is an operator attestation, not legal validation by this software. A regulator/domain reviewer must verify the order and calculation before real financial interpretation.


For user-supplied NetCDF analysis grids, the optional xarray adapter inspects named coordinates/units and extracts a nearest native grid cell; it does not regrid. GRIB forecast issue/valid times and multi-dimensional ensemble/pressure levels require an explicit adapter and benchmark-specific validation.
