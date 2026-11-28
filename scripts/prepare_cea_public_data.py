"""Download and prepare the public CEA renewable generation data portal exports.

The portal mirror identifies CEA as source; the data contain daily energy,
not sub-hourly telemetry. Raw files and derived CSVs are kept outside Git.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/india_data_portal"
OUT = ROOT / "data/processed"
DATASET = "https://ckandev.indiadataportal.com/dataset/6b0ff86f-1a92-40a6-93fa-086be0334c8e/resource/"
RESOURCES = {
    "daily_state": "f009766a-c8b1-4322-91dd-f13dd653b45b/download/daily-renewable-energy-generation.csv",
    "daily_station": "9eef0369-a0ed-42c5-890e-e1f2bce2f6cf/download/interstate-generating-stationisgs-renewable-energy-generation.csv",
}
PROVENANCE = "Central Electricity Authority (CEA) daily renewable reports via India Data Portal"
SELECTION_CUTOFF = pd.Timestamp("2024-12-31")
EVALUATION_END = pd.Timestamp("2025-12-31")


def fetch(key: str) -> Path:
    path = RAW / f"{key}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with urlopen(DATASET + RESOURCES[key], timeout=120) as response:
            path.write_bytes(response.read())
    return path


def write(frame: pd.DataFrame, path: Path, metadata: dict) -> None:
    frame.to_csv(path, index=False)
    metadata = {**metadata, "rows": len(frame), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    path.with_suffix(".metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    state_source = pd.read_csv(fetch("daily_state"))
    state_source["date"] = pd.to_datetime(state_source.date, errors="raise")
    national = state_source[state_source.state_name.eq("All India")].copy().sort_values("date")
    if national.date.duplicated().any():
        raise ValueError("duplicate All India dates in source")
    national = national.rename(columns={"date": "timestamp", "wind_energy": "wind_generation_mu_day", "solar_energy": "solar_generation_mu_day", "other_renewable_energy": "other_renewable_mu_day", "total_renewable_energy": "total_renewable_mu_day"})
    national.insert(0, "site_id", "india_national_cea")
    national["timestamp"] = national.timestamp.dt.strftime("%Y-%m-%dT00:00:00Z")
    national["source"] = PROVENANCE
    national_path = OUT / "india_cea_national_daily.csv"
    write(national[["site_id", "timestamp", "wind_generation_mu_day", "solar_generation_mu_day", "other_renewable_mu_day", "total_renewable_mu_day", "source"]], national_path, {
        "source_page": "https://www.indiadataportal.com/dataset/power/resource/f009766a-c8b1-4322-91dd-f13dd653b45b",
        "source_dataset": "CEA reported daily renewable energy generation by state and all-India",
        "units": "MU/day as published by CEA; no resampling or imputation",
        "license": "Open Data Commons Attribution License (as listed by India Data Portal)",
        "period": [national.timestamp.iloc[0], national.timestamp.iloc[-1]],
    })

    station = pd.read_csv(fetch("daily_station"))
    station["date"] = pd.to_datetime(station.date, errors="raise")
    station = station[(station.type.isin(["Solar", "Wind"])) & (station.date <= EVALUATION_END)].copy()
    selection_data = station[station.date <= SELECTION_CUTOFF]
    selection_dates = pd.DatetimeIndex(selection_data.date.drop_duplicates().sort_values())
    dates = pd.date_range(selection_dates.min(), EVALUATION_END, freq="D", tz="UTC")
    report_dates = pd.DatetimeIndex(station.date.drop_duplicates().sort_values()).tz_localize("UTC")
    rows = []
    selected = {}
    selected_keys = []
    for (kind, state, name), group in selection_data.groupby(["type", "state_name", "station"], sort=True):
        # Define the site cohort from train/validation years only; the 2025 holdout cannot affect it.
        if group.date.nunique() != len(selection_dates) or group.date.duplicated().any():
            continue
        capacity_mw_median = float(group.installed_capacity.median())
        group = station[(station.type == kind) & (station.state_name == state) & (station.station == name)]
        selected_keys.append((kind, state, name, group))
        selected.setdefault(kind.lower(), []).append({"state": state, "station": name, "capacity_mw_median_through_2024": capacity_mw_median})
    for kind, state, name, group in selected_keys:
        indexed = group.set_index("date").reindex(dates.tz_localize(None))
        indexed["generation_lag_365d"] = indexed.actual_generation.shift(365)
        site_id = f"{state.strip().lower().replace(' ', '_')}::{name.strip().lower().replace(' ', '_')}"
        for date, row in indexed.iterrows():
            phase = 2 * math.pi * (date.day_of_year - 1) / 365.2425
            rows.append({
                "site_id": site_id,
                "timestamp": date.strftime("%Y-%m-%dT00:00:00Z"),
                "technology": kind.lower(),
                "generation_mu_day": row.actual_generation,
                "capacity_mw": row.installed_capacity,
                "generation_lag_365d": row.generation_lag_365d,
                "season_sin": math.sin(phase),
                "season_cos": math.cos(phase),
                "year_index": (date.year - 2019) + (date.day_of_year - 1) / 365.2425,
                "source": PROVENANCE,
            })
    panel = pd.DataFrame(rows).sort_values(["site_id", "timestamp"])
    panel_path = OUT / "india_cea_complete_stations_daily.csv"
    write(panel, panel_path, {
        "source_page": "https://www.indiadataportal.com/dataset/power/resource/9eef0369-a0ed-42c5-890e-e1f2bce2f6cf",
        "source_dataset": "CEA reported ISGS station daily renewable generation",
        "license": "Open Data Commons Attribution License (as listed by India Data Portal)",
        "units": "generation MU/day; operational capacity MW",
        "selection": "Solar/wind stations present on every published report date through 2024-12-31 (cohort fixed before test); rows reindexed daily through 2025-12-31 with absent reports left NaN",
        "period": [dates.min().isoformat(), dates.max().isoformat()],
        "cohort_selection_cutoff": SELECTION_CUTOFF.date().isoformat(),
        "evaluation_cutoff": EVALUATION_END.date().isoformat(),
        "published_report_dates": len(report_dates),
        "selected_stations": selected,
        "negative_generation_values_retained": int((panel.generation_mu_day < 0).sum()),
        "missing_generation_values_retained": int(panel.generation_mu_day.isna().sum()),
    })
    station_files = {}
    for technology in ("solar", "wind"):
        subset = panel[panel.technology.eq(technology)].copy()
        path = OUT / f"india_cea_{technology}_stations_daily.csv"
        write(subset.drop(columns="technology"), path, {
            "source_page": "https://www.indiadataportal.com/dataset/power/resource/9eef0369-a0ed-42c5-890e-e1f2bce2f6cf",
            "source_dataset": "CEA reported ISGS station daily renewable generation",
            "license": "Open Data Commons Attribution License (as listed by India Data Portal)",
            "technology": technology,
            "units": "generation MU/day; operational capacity MW",
            "selection": "stations present on every published report date through 2024-12-31 (cohort fixed before test); rows reindexed daily through 2025-12-31 with absent reports left NaN",
            "period": [dates.min().isoformat(), dates.max().isoformat()],
            "cohort_selection_cutoff": SELECTION_CUTOFF.date().isoformat(),
            "evaluation_cutoff": EVALUATION_END.date().isoformat(),
            "selected_stations": selected[technology],
            "negative_generation_values_retained": int((subset.generation_mu_day < 0).sum()),
            "missing_generation_values_retained": int(subset.generation_mu_day.isna().sum()),
        })
        station_files[technology] = {"csv": str(path.relative_to(ROOT)), "rows": len(subset)}
        qc = subset.drop(columns="technology").copy()
        qc["generation_reported_mu_day"] = qc.generation_mu_day
        physical_max = qc.capacity_mw * 24.0 / 1000.0
        impossible = qc.generation_mu_day.notna() & ((qc.generation_mu_day < 0) | (qc.generation_mu_day > physical_max * 1.05))
        qc["generation_qc_flag"] = "ok"
        qc.loc[qc.generation_mu_day.isna(), "generation_qc_flag"] = "source_missing"
        qc.loc[impossible, "generation_qc_flag"] = "outside_daily_energy_capacity_limit"
        qc.loc[impossible, "generation_mu_day"] = float("nan")
        qc["generation_lag_365d"] = qc.groupby("site_id", sort=False).generation_mu_day.shift(365)
        qc_path = OUT / f"india_cea_{technology}_stations_physics_qc.csv"
        test_mask = qc.timestamp.between("2025-01-01T00:00:00Z", "2025-12-31T00:00:00Z")
        write(qc, qc_path, {
            "source_page": "https://www.indiadataportal.com/dataset/power/resource/9eef0369-a0ed-42c5-890e-e1f2bce2f6cf",
            "license": "Open Data Commons Attribution License (as listed by India Data Portal)",
            "technology": technology,
            "units": "generation MU/day; operational capacity MW",
            "physics_screen": "flag generation < 0 or > 1.05 * capacity_MW * 24 / 1000 MU/day; 5% headroom is an analyst-chosen data-quality screen, not an ANRF/CEA rule",
            "raw_generation_column": "generation_reported_mu_day",
            "model_generation_column": "generation_mu_day; flagged records set missing, not deleted or imputed",
            "flag_counts_all": qc.generation_qc_flag.value_counts().to_dict(),
            "flag_counts_2025": qc.loc[test_mask, "generation_qc_flag"].value_counts().to_dict(),
            "cohort_selection_cutoff": SELECTION_CUTOFF.date().isoformat(),
            "evaluation_cutoff": EVALUATION_END.date().isoformat(),
        })
        station_files[technology]["physics_qc_csv"] = str(qc_path.relative_to(ROOT))
    print(json.dumps({"national_csv": str(national_path.relative_to(ROOT)), "national_rows": len(national), "station_panel_csv": str(panel_path.relative_to(ROOT)), "station_rows": len(panel), "stations": {k: len(v) for k, v in selected.items()}, "technology_files": station_files}, indent=2))


if __name__ == "__main__":
    main()
