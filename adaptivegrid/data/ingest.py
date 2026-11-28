"""Strict CSV ingestion with time/provenance validation; no imputation by default."""
from pathlib import Path
import pandas as pd

REQUIRED = {"timestamp", "site_id"}

class DataContractError(ValueError):
    pass

def load_observations(path: str | Path, *, timestamp_col: str = "timestamp") -> pd.DataFrame:
    frame = pd.read_csv(path)
    missing = REQUIRED - set(frame.columns)
    if missing:
        raise DataContractError(f"Missing required columns: {sorted(missing)}")
    frame[timestamp_col] = pd.to_datetime(frame[timestamp_col], utc=True, errors="coerce")
    if frame[timestamp_col].isna().any():
        raise DataContractError("Invalid timestamp; expected ISO-8601 issue/observation time")
    if frame.duplicated(["site_id", timestamp_col]).any():
        raise DataContractError("Duplicate site/timestamp rows; resolve explicitly before ingestion")
    if "source" not in frame:
        frame["source"] = "unspecified-user-input"
    return frame.sort_values(["site_id", timestamp_col]).reset_index(drop=True)
