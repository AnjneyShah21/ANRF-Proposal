"""Download and prepare the public POSOCO regional renewable-generation dataset.

Data: Hunt & Bloomfield (2024), Zenodo record 7824872, CC BY 4.0.
The resulting rows are daily regional energy (MU/day), not plant telemetry or
15-minute grid data. The script keeps the original observations unmodified.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/india_zenodo"
OUT = ROOT / "data/processed/india_posoco_daily.csv"
RECORD = "https://zenodo.org/records/7824872"
API = "https://zenodo.org/api/records/7824872/files/"
FILES = {
    "solar": "POSOCO_reported_solar_MU_daily.csv",
    "wind": "POSOCO_reported_wind_MU_daily.csv",
}


def fetch(name: str) -> Path:
    path = RAW / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with urlopen(API + name + "/content", timeout=90) as response:
            path.write_bytes(response.read())
    return path


def main() -> None:
    tables = {}
    for kind, filename in FILES.items():
        table = pd.read_csv(fetch(filename))
        table["Date"] = pd.to_datetime(table["Date"], errors="raise")
        table = table.rename(columns={c: f"{kind}_{c.lower()}_mu_day" for c in table.columns if c != "Date"})
        tables[kind] = table
    frame = tables["solar"].merge(tables["wind"], on="Date", how="inner", validate="one_to_one")
    frame = frame.sort_values("Date").reset_index(drop=True)
    frame.insert(0, "site_id", "india_national_posoco")
    frame.insert(1, "timestamp", frame.pop("Date").dt.strftime("%Y-%m-%dT00:00:00Z"))
    frame["source"] = "POSOCO reported regional daily generation via Hunt & Bloomfield (2024), Zenodo 7824872"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT, index=False)
    meta = {
        "source_record": RECORD,
        "doi": "10.5281/zenodo.7824872",
        "paper_doi": "10.1002/met.2196",
        "license": "CC BY 4.0",
        "variables": "reported daily renewable energy by Indian grid region; MU/day",
        "join": "inner join on source Date; no imputation or resampling",
        "rows": len(frame),
        "start_date": frame.timestamp.iloc[0],
        "end_date": frame.timestamp.iloc[-1],
        "sha256": hashlib.sha256(OUT.read_bytes()).hexdigest(),
        "limitations": [
            "daily national/regional aggregates, not site or plant output",
            "not 15-minute observations and not suitable to claim the ANRF resolution requirement",
            "weather covariates and forecast-issued inputs are not included",
            "solar and wind overlap ends with the source record in 2022",
        ],
    }
    OUT.with_suffix(".metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps({"csv": str(OUT.relative_to(ROOT)), **meta}, indent=2))


if __name__ == "__main__":
    main()
