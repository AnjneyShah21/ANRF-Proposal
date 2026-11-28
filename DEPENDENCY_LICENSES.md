# Dependency and data license notes

The project-authored code and documentation are under the [ANRF Open License](LICENSE), using the official license text linked from the [AISE programme page](https://www.anrfonline.in/ANRF/AbstractFilePath?FileName=OL_AISE.pdf&FileType=E&PathKey=DOCUMENT_TEMPLATE). This license does not change the terms of external datasets, pretrained models, firmware libraries or Python dependencies.

`pyproject.toml` lists direct runtime dependencies and optional MQTT/test dependencies. The development environment queried for this prototype reported the following direct-package license expressions; these are an environment snapshot, not a complete release SBOM:

| Package | Development version | License expression reported by installed metadata |
|---|---:|---|
| NumPy | 2.5.4 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 |
| pandas | 3.1.0 | BSD-3-Clause |
| PyTorch | 2.14.1 | Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause AND BSL-1.0 AND MIT |
| FastAPI | 0.162.0 | MIT |
| Pydantic | 2.14.1 | MIT |
| Uvicorn | 0.54.0 | BSD-3-Clause |
| pytest (test extra) | 9.1.1 | MIT |
| paho-mqtt (optional MQTT extra) | not installed here | Verify the resolved release and license before deployment |

Runtime `pyproject.toml` uses minimum version constraints, not a lockfile. Transitive dependencies can change at install time. Before a public release, generate an SBOM from a locked, clean environment and review all package, model, data and firmware-library terms for the intended operational/commercial use. No complete SBOM or commercial-use review is claimed yet.

The NASA POWER dataset used for the local example is not bundled. Its provider, endpoint, parameters, units, retrieval time and data role are recorded in the local metadata sidecar, which is also excluded from Git. Review current NASA data terms before redistributing any downloaded data. ANRF benchmark files and site data are not included.
