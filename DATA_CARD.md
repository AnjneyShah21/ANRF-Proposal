# Data card

No third-party or observed dataset is bundled. The ingestion API accepts user-supplied CSV and adds an `unspecified-user-input` provenance label if no source column is provided. It rejects bad/duplicate timestamps and does not impute missing values.

The research plan targets official ERA5, ERA5-Land, 100 surface stations, Meteosat-9 Indian Ocean Data Coverage, IMERG Final V07, ECMWF IFS, and climatology assets as described in the supplied challenge brief. Access, exact product versions, license, variables, grid, resolution and benchmark-specific rules must be checked against ANRF-provided files before use. Solcast/SolarGIS and site-generation records require explicit terms/authorization. Do not redistribute restricted data. Do not use official 2025 evaluation records for training or tuning.

## Optional development source

The repository can download a single point/year from NASA POWER hourly API. The included local experiment used the Bengaluru point and 2024 for T2M, RH2M, WS10M, ALLSKY_SFC_SW_DWN and PRECTOTCORR in UTC. API-reported units, returned coordinate and retrieval timestamp are stored in a local metadata sidecar. This is a parameter-dependent native-resolution development product, not the ANRF reference benchmark, and does not meet or imply the ANRF spatial/temporal target. It contains no plant generation, cloud field, or calibrated station observation in the included parameter set. 2025 and later are rejected in the development downloader.
