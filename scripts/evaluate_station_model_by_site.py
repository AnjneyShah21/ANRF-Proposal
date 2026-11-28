"""Compute the fixed-test metrics for each station from a trained CSV run."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adaptivegrid.models.metrics import mae, rmse
from adaptivegrid.models.shared_weather import SharedWeatherModel
from adaptivegrid.models.training import _physical_projection


def evaluate(csv_path: str, model_dir: str, head: str) -> list[dict]:
    model_dir = Path(model_dir)
    meta = json.loads((model_dir / "run.json").read_text())
    model_path = model_dir / meta["checkpoint"]
    actual_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()
    if actual_hash != meta["checkpoint_sha256"]:
        raise ValueError("checkpoint hash does not match run metadata")
    state = torch.load(model_path, map_location="cpu", weights_only=True)
    model = SharedWeatherModel(state["variables"], state["width"], state["horizons"], state["quantiles"])
    model.load_state_dict(state["state_dict"])
    model.eval()
    frame = pd.read_csv(csv_path)
    frame["timestamp"] = pd.to_datetime(frame.timestamp, utc=True, errors="raise")
    feature_cols = meta["feature_cols"]
    target_col = meta.get(f"{head}_col")
    if not target_col:
        raise ValueError(f"run has no {head} target")
    lead_steps = meta["lead_steps"]
    lookback = meta["lookback"]
    stats = meta["target_stats"][head]
    target_idx = meta["target_columns"][head].index(target_col)
    interval_seconds = meta["sample_interval_seconds"]
    split = meta["split_policy"]
    if split["mode"] != "fixed_target_time":
        raise ValueError("per-station report expects a fixed target-date test split")
    test_start = pd.to_datetime(split["test_start"], utc=True)
    test_end = pd.to_datetime(split["test_end"], utc=True)
    rows = []

    for site_id, group in frame.sort_values("timestamp").groupby("site_id", sort=True):
        group = group.reset_index(drop=True)
        xvalues = group[feature_cols].to_numpy(dtype=np.float32)
        targets = list(dict.fromkeys(feature_cols + [target_col]))
        yvalues = group[targets].to_numpy(dtype=np.float32)
        target_pos = targets.index(target_col)
        samples = []
        for i in range(lookback - 1, len(group) - max(lead_steps)):
            indices = [i + lead for lead in lead_steps]
            if not np.isfinite(xvalues[i-lookback+1:i+1]).all() or not np.isfinite(yvalues[indices]).all():
                continue
            target_times = [group.loc[j, "timestamp"] for j in indices]
            if not all(test_start <= t <= test_end for t in target_times):
                continue
            samples.append((i, indices, xvalues[i-lookback+1:i+1].copy(), target_times))
        if not samples:
            continue
        x = np.stack([s[2] for s in samples])
        x = ((x - np.asarray(meta["x_mean"], dtype=np.float32)) / np.asarray(meta["x_std"], dtype=np.float32)).astype(np.float32)
        with torch.no_grad():
            output = model(torch.from_numpy(x))[head]
        mean = np.asarray(stats["mean"], dtype=np.float32)
        scale = np.asarray(stats["std"], dtype=np.float32)
        predictions = output["point"].numpy() * scale + mean
        variable_names = meta["target_columns"][head]
        predictions, _ = _physical_projection(head, variable_names, predictions, output["quantiles"].numpy() * scale[None, None, :, None] + mean[None, None, :, None])
        for h, lead in enumerate(lead_steps):
            truth = np.asarray([yvalues[s[1][h], target_pos] for s in samples], dtype=float)
            pred = predictions[:, h, target_idx]
            persistence = np.asarray([group.loc[s[0], target_col] for s in samples], dtype=float)
            seasonal = np.asarray([group.loc[s[1][h] - 365, target_col] if s[1][h] >= 365 else np.nan for s in samples], dtype=float)
            if head in ("solar", "wind"):
                persistence = np.maximum(persistence, 0)
                seasonal = np.maximum(seasonal, 0)
            result = {
                "site_id": site_id,
                "head": head,
                "lead_days": int(lead),
                "n": int(len(truth)),
                "rmse": rmse(truth, pred),
                "mae": mae(truth, pred),
                "persistence_rmse": rmse(truth, persistence),
                "rmse_skill_vs_persistence_percent": 100 * (rmse(truth, persistence) - rmse(truth, pred)) / rmse(truth, persistence) if rmse(truth, persistence) else None,
            }
            valid = np.isfinite(seasonal)
            if valid.any():
                seasonal_rmse = rmse(truth[valid], seasonal[valid])
                model_rmse = rmse(truth[valid], pred[valid])
                result.update({"seasonal_naive_365d_n": int(valid.sum()), "seasonal_naive_365d_rmse": seasonal_rmse, "rmse_skill_vs_seasonal_naive_365d_percent": 100 * (seasonal_rmse - model_rmse) / seasonal_rmse if seasonal_rmse else None})
            rows.append(result)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("csv")
    parser.add_argument("model_dir")
    parser.add_argument("--head", choices=("solar", "wind", "net_load"), required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = evaluate(args.csv, args.model_dir, args.head)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(result).to_csv(output, index=False)
    print(json.dumps({"output": str(output), "station_rows": len(result)}, indent=2))


if __name__ == "__main__":
    main()
