# Data card

No third-party or observed dataset is bundled. The ingestion API accepts user-supplied CSV and adds an `unspecified-user-input` provenance label if no source column is provided. It rejects bad/duplicate timestamps and does not impute missing values.

The research plan targets official ERA5, ERA5-Land, 100 surface stations, Meteosat-9 Indian Ocean Data Coverage, IMERG Final V07, ECMWF IFS, and climatology assets as described in the supplied challenge brief. Access, exact product versions, license, variables, grid, resolution and benchmark-specific rules must be checked against ANRF-provided files before use. Solcast/SolarGIS and site-generation records require explicit terms/authorization. Do not redistribute restricted data. Do not use official 2025 evaluation records for training or tuning.
