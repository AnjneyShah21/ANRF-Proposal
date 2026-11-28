# Data card

No third-party or observed dataset is bundled. The ingestion API accepts user-supplied CSV and adds an `unspecified-user-input` provenance label if no source column is provided. It rejects bad/duplicate timestamps and does not impute missing values.

The research plan targets official ERA5, ERA5-Land, 100 surface stations, Meteosat-9 Indian Ocean Data Coverage, IMERG Final V07, ECMWF IFS, and climatology assets as described in the supplied challenge brief. Access, exact product versions, license, variables, grid, resolution and benchmark-specific rules must be checked against ANRF-provided files before use. Solcast/SolarGIS and site-generation records require explicit terms/authorization. Do not redistribute restricted data. Do not use official 2025 evaluation records for training or tuning.

## Optional development source

The repository can download a single point/year from NASA POWER hourly API. The included local experiment used the Bengaluru point and 2024 for T2M, RH2M, WS10M, ALLSKY_SFC_SW_DWN and PRECTOTCORR in UTC. API-reported units, returned coordinate and retrieval timestamp are stored in a local metadata sidecar. This is a parameter-dependent native-resolution development product, not the ANRF reference benchmark, and does not meet or imply the ANRF spatial/temporal target. It contains no plant generation, cloud field, or calibrated station observation in the included parameter set. 2025 and later are rejected in the development downloader.

## Public India renewable generation

The preparation script downloads the POSOCO-reported daily solar and wind generation CSVs from [Hunt & Bloomfield's Zenodo record 7824872](https://zenodo.org/records/7824872), DOI 10.5281/zenodo.7824872, CC BY 4.0. The CSVs report daily energy by five grid regions in MU/day (solar 2017–2022; wind 2012–2022). The joint pilot uses 1,918 overlapping daily observations from 2017-08-01 through 2022-10-31. It is actual reported Indian generation, but only daily regional aggregates: it is not plant SCADA, quarter-hourly data, a current series, or a weather-forecast input. The canonical join is an exact-date inner join without imputation. A chronological pilot using these data underperforms persistence; see the result report before reusing it.
