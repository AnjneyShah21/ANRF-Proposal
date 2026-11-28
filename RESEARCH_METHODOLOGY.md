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
