# AdaptiveGrid AI research proposal (working draft)

**Full title:** AdaptiveGrid AI: An India-Specific Multimodal Weather Foundation Model with Uncertainty-Aware Renewable Energy Forecasting, Federated Edge Intelligence and Grid Integration
**Target:** ANRF AISE Category B, Challenge 6. This draft is not an application, approval, or evidence of partner commitment. Exact challenge specification must be rechecked against official files.

## 1. Executive summary

We propose a research programme to test whether shared multimodal weather representations, calibrated renewable power forecasts, and constrained resource-aware inference can improve forecasting utility for Indian renewable integration while accounting for compute, communication and grid risk. The local repository provides a trainable shared encoder scaffold, physical solar/wind baselines, quantile output, GARA scoring, federated tensor aggregation and simulated battery/grid utilities. It contains no observed dataset or trained checkpoint. The scientific programme depends on official benchmark data, institutional compute, domain expertise and a qualified consortium.

## 2. Background, motivation and challenge alignment

Solar and wind output vary with cloud, irradiance, temperature, wind and site conditions. Forecast uncertainty affects schedules, reserves, storage and deviations. The ANRF AISE page emphasizes advanced AI, open/interoperable scientific outputs, and Category B Challenge 6 targets renewable forecasting and grid integration. The supplied brief identifies national coverage, high temporal/spatial targets, fixed-checkpoint benchmark comparison and prospective/host stages; exact specification details are pending authoritative access. A compact neural prototype does not meet the full foundation-model challenge.

## 3. Literature and research gap

GraphCast, Pangu-Weather, FourCastNet, ClimaX and Aurora illustrate modern global weather architectures (see `research/LITERATURE_REVIEW.md`). Their transfer to India-specific renewable tasks, local observations and resource-constrained distributed deployments needs direct evaluation. We will compare rather than assume superiority. A focused literature review across Indian weather data assimilation, satellite nowcasting, renewable power calibration, federated learning, adaptive inference and Indian DSM is needed before asserting novelty.

## 4. Questions and hypotheses

RQ1: Can a shared multimodal representation transfer across weather variables, geography, horizons and solar/wind/load heads?
H1: Transfer may improve held-out-region/lead scores over separately trained baselines; test by frozen splits and per-combination metrics.
RQ2: Can constrained GARA preserve forecast reliability under compute/network limitations while reducing measured inference/communication cost?
H2: The policy may reduce cost subject to predeclared reliability and deadline constraints; test against fixed local and remote policies.
RQ3: Can federated site adapters improve site-specific quality under non-IID conditions while retaining raw data locally?
H3: FedAvg/personalized variants may improve some site metrics; assess heterogeneity, calibration, communication and privacy limits. No hypothesis is presumed true.

## 5. Proposed contributions

1. India-specific multimodal shared weather representation and transfer study.
2. Proposed GARA decision policy balancing energy, latency, communication, forecast uncertainty, grid risk and switching overhead.
3. Hardware/network context tied to local weather-power calibration and inference placement.
4. Resource-aware federated site adaptation evaluated under non-IID data.
5. Decision-oriented grid/battery and verified jurisdiction-specific financial assessment.

## 6. Architecture and model

Stage satellite/station/NWP/analysis modalities with explicit issue/valid time, masks, provenance and units. Encode space/time/location and variables into a shared latent; attach multi-horizon weather quantile and renewable downstream heads. Explore neural operators/graph models and distillation only after verifying data, compute and license. Current `SharedWeatherModel` is a temporal tabular scaffold without spatial or satellite encoder. Develop local, regional and national configurations; never represent interpolated coarse input as validated fine-resolution inference.

## 7. Dataset and split methodology

Target official products: ERA5/ERA5-Land, specified surface stations, Meteosat-9 IODC, IMERG Final V07, IFS and climatology; optional authorized site/plant records and calibrated sensors. Obtain official data files, exact variable definitions, license, coverage, resolution and fixed benchmark procedure. Preserve provenance and issue time; perform QC and unit/time/spatial alignment with logged operations. Separate training, validation, held-out locations and periods; exclude reserved evaluation 2025 data from fitting/tuning. No dataset is bundled today.

## 8. Application methods

- **Multimodal nowcasting:** satellite image sequences, station observations and available NWP at quarter-hour issue cadence, leads to six hours; evaluate cloud/irradiance and weather against valid references.
- **Probabilistic forecasting:** configurable 0.05–0.95 quantiles, pinball, coverage, width and CRPS where justified; calibrate on permitted validation set.
- **Weather-to-power:** PV physics baseline using GHI/temperature/site parameters plus learned residuals; turbine curve with hub-height/terrain assumptions; report kW/MW and settlement energy without conflating capacity and output.
- **Rooftop/net-load:** aggregate authorized site generation and demand, preserve site/privacy controls, test held-out sites and distribution aggregation.

## 9. Hardware and networking

Low-voltage lab demonstrator: ESP32, small PV panel, appropriately rated INA219/INA226, calibrated temperature probes, calibrated irradiance instrument where possible, protected load and Wi-Fi gateway. Use voltage-current measurements for generation verification; compute CPU energy separately. Uncalibrated light sensor is only a proxy. MQTT messages carry site/device/time/unit/source/quality/sequence and use authenticated TLS in deployment. No mains/public grid connection. Firmware is a sample pending hardware validation.

## 10. GARA formulation

At issue time choose feasible action `a` minimizing `J=αE+βL+γC+δF+εG+ηS`, where compute energy, end-to-end latency, communication, forecast risk, grid imbalance risk and switching/migration overhead are normalized to measured scales. Enforce memory, deadline, minimum reliability and authenticated node availability constraints before scoring. Use hysteresis/dwell time and explicit degraded cached/persistence fallback. Costs and weights are research parameters, not validated operating policy. Log candidate scores, resource freshness, uncertainty and reason; no future truth enters decisions.

## 11. Federated learning

Begin with synthetic partitioning only for software checks, then authorized geographically separated clients. Compare local-only, permitted centralized reference, FedAvg and personalized adapters. Use common architecture and validate update shapes, client identity, model version and outliers. Schedule only when forecasting workload permits. Evaluate non-IID generalization, calibration, convergence, dropouts, communication and energy. FL does not itself guarantee privacy; secure aggregation/DP are future work unless separately implemented and audited.

## 12. Grid and DSM evaluation

Simulated balance is demand minus renewable generation; battery SOC includes charge/discharge efficiencies, bounds and power limits. Assess forecast-aware scheduling/recommendations only, with no live control. DSM engine requires verified jurisdiction/effective-date-specific rules and actual schedule/actual generation; current function accepts configurable rates solely for code-path validation. Separate settlement charges from lost revenue and compare against IFS, climatology, host forecast and proposed model when authorized data exists.

## 13. Benchmarks and experiments

Freeze checkpoint/config/preprocessing/code hash. Evaluate every official variable/reference/lead/location independently against both IFS and climatology. The supplied prompt reports a 10% RMSE-improvement acceptance target and absolute thresholds awaiting benchmark specification; do not claim compliance until retrieved and scored. Also evaluate MAE, bias, quantile scores, coverage, lead/season/site breakdowns, runtime, memory, energy and communication. Do not train/update fixed benchmark checkpoint during evaluation. GARA/FL policies run as separate, permitted experiments.

Ablations: shared vs separate heads; modality masking; physics baseline vs residual learner; calibration; GARA risk/resource inputs and each cost term; local vs remote; FL client schedule/aggregation; site personalization. Repeat seeds and report uncertainty/confidence intervals.

**Preliminary software experiment (not an ANRF result):** A compact shared temporal model was trained and evaluated on a single Bengaluru NASA POWER hourly point series for 2024. It beat persistence for several 6-hour weather-variable forecasts but not consistently at 1-hour or 24-hour leads. It used hourly parameter-dependent native resolution and no plant generation. Because the NASA series was retrieved in 2026 and its availability before the Annexure cutoff has not been established, the run is not claimed to be eligible preliminary benchmark evidence. Full variable/lead metrics, split times, hash and reproduction steps are in [`research/results/nasa_power_bengaluru_2024.md`](../results/nasa_power_bengaluru_2024.md). It supports pipeline execution only; it establishes neither national transfer nor calibrated uncertainty.

## 14. Three-year work packages and roadmap (subject to call rules)

- **WP1, months 1–6:** Consortium/data governance; official specification mapping; baseline ingestion/evaluation; TRL 3 prototype review.
- **WP2, months 4–15:** Shared model, multimodal nowcast and regional transfer; calibrated solar/wind heads; hardware rig and edge pipeline.
- **WP3, months 10–24:** National-scale training/benchmark using authorized GPU-as-a-Service/HPC; FL adapters; GARA and grid/DSM evaluations.
- **WP4, months 18–36:** Independent validation, fixed checkpoint and prospective test; host readiness, security, operator/schema review; open deliverables.

These are proposed research phases, not funded duration commitments. Preliminary TRL 3 is a demonstrable prototype target only. TRL 4–5 require benchmark and prospective validation; TRL 6 requires 30-day host readiness; TRL 7 requires sustained live operation and host/ANRF acceptance per authoritative requirements. None are claimed complete.

## 15. Infrastructure and collaboration

Requires official reference data, compute through applicable MeitY GPU-as-a-Service/authorized HPC, storage, calibrated lab sensors, grid/meteorology/PV/wind expertise and authorized generation/host data. Fill with human-confirmed lead institution, PI/Co-PIs, translational partner, roles, institutional approvals and host only after commitments exist. No faculty, institution or partner is invented here. Programme page describes consortium/partner eligibility and budget constraints; applicants must verify the live call and portal instructions.

## 16. Deliverables

Reproducible ingestion and scoring code, configs, container, model/data cards, eligible checkpoints, forecasts/scores, benchmark reports, SBOM/license inventory, hardware/MQTT protocol, GARA/FL/grid experiments, risk/readiness records and public code/model contribution where rights permit.

## 17. Risks and mitigation

Data access/licensing: request official assets early, retain manifests; domain shift: held-out climatic regions; calibration failure: report reliability and fallback; compute scale: progressive profiles and profiled workloads; sensor error: calibration/provenance; network outage: bounded cache/degraded flag; FL security: authenticated clients and rollback; DSM regulatory change: effective-dated jurisdiction configs; partner/host absence: no operational claims and explicit stage gate.

## 18. Reproducibility, ethics, security and governance

Archive split manifest, code/config/dependency/data/checkpoint hashes, seeds, hardware and scoring version. Minimize site data and secure transport/access; local storage and FL are not privacy guarantees. No autonomous grid control, sensitive data publication, fabricated outcomes or unsupported licensing. Apply verified ANRF Open License only when eligibility and exact terms are confirmed.

## 19. Limitations and expected outcomes

Current repository is an untrained software proof of concept with no dashboard, official data, calibrated sensors, site records, benchmark metrics, prospective evaluation or host. Expected outcomes are hypotheses: shared representation transfer, reliability-cost tradeoff evidence, site adaptation and operationally relevant grid evaluation. Success and funding are not guaranteed.

## 20. References

See `research/LITERATURE_REVIEW.md` and official-source links in `ANRF_REQUIREMENTS.md`. Add verified DSM regulations, dataset documentation, modern forecasting studies and current official benchmark references before submission; this draft does not assert a complete systematic review.
