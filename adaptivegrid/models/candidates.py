"""Train and run compact alternative forecasting models for GARA experiments."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from adaptivegrid.models.training import make_windows, _physical_projection


class SequencePointModel(nn.Module):
    def __init__(self, architecture: str, variables: int, width: int, horizons: int):
        super().__init__()
        if architecture == "lstm":
            self.encoder = nn.LSTM(variables, width, batch_first=True)
            self.head = nn.Linear(width, horizons)
        elif architecture == "cnn1d":
            self.encoder = nn.Sequential(
                nn.Conv1d(variables, width, kernel_size=3, padding=2), nn.GELU(),
                nn.Conv1d(width, width, kernel_size=3, dilation=2, padding=4), nn.GELU(),
                nn.AdaptiveAvgPool1d(1), nn.Flatten(),
            )
            self.head = nn.Linear(width, horizons)
        else:
            raise ValueError("architecture must be lstm or cnn1d")
        self.architecture = architecture

    def forward(self, x):
        if self.architecture == "lstm":
            _, (hidden, _) = self.encoder(x)
            encoded = hidden[-1]
        else:
            encoded = self.encoder(x.transpose(1, 2))
        return self.head(encoded)


def _mse_rmse(actual, predicted):
    return float(np.sqrt(np.mean(np.square(actual - predicted))))


def train_candidates(csv_path: str, output_dir: str, *, feature_cols: list[str], target_col: str,
                     head: str, lookback: int = 30, leads: tuple[int, ...] = (1, 7),
                     train_end: str = "2023-12-31", validation_end: str = "2024-12-31",
                     test_start: str = "2025-01-01", test_end: str = "2025-12-31",
                     epochs: int = 8, width: int = 32, batch_size: int = 128,
                     random_forest_trees: int = 150, seed: int = 7) -> dict:
    """Fit LSTM, 1D CNN and Random Forest using identical date-locked windows."""
    if head not in ("solar", "wind", "net_load"):
        raise ValueError("head must be solar, wind or net_load")
    frame = pd.read_csv(csv_path)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, errors="coerce")
    if frame.timestamp.isna().any() or "site_id" not in frame:
        raise ValueError("CSV requires valid timestamps and site_id")
    if target_col not in frame or not set(feature_cols) <= set(frame):
        raise ValueError("target/features are missing from CSV")
    arrays = make_windows(frame, feature_cols=feature_cols, weather_cols=feature_cols,
                          **{f"{head}_col": target_col}, lookback=lookback, leads=leads)
    dates = arrays.target_time
    train_cut, val_cut, test_lo, test_hi = [pd.Timestamp(v, tz="UTC").value for v in (train_end, validation_end, test_start, test_end)]
    train = np.all(dates <= train_cut, axis=1)
    validation = np.all((dates > train_cut) & (dates <= val_cut), axis=1)
    test = np.all((dates >= test_lo) & (dates <= test_hi), axis=1)
    if min(int(train.sum()), int(validation.sum()), int(test.sum())) == 0:
        raise ValueError("date windows produced an empty train, validation or test split")
    x = arrays.x
    y = arrays.y[head][..., 0]
    x_mean = x[train].reshape(-1, x.shape[-1]).mean(0)
    x_scale = x[train].reshape(-1, x.shape[-1]).std(0)
    x_scale[x_scale < 1e-8] = 1
    y_mean = y[train].mean()
    y_scale = y[train].std()
    if y_scale < 1e-8:
        y_scale = 1.0
    x_scaled = ((x - x_mean) / x_scale).astype(np.float32)
    y_scaled = ((y - y_mean) / y_scale).astype(np.float32)
    train_x, train_y = x_scaled[train], y_scaled[train]
    val_x, val_y = x_scaled[validation], y[validation]
    test_x, test_y = x_scaled[test], y[test]
    baseline_val = arrays.persistence[head][validation, :, 0]
    baseline_test = arrays.persistence[head][test, :, 0]

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    manifest = {
        "head": head, "target_col": target_col, "feature_cols": feature_cols,
        "lookback": lookback, "lead_steps": list(leads), "width": width,
        "train_targets": int(train.sum()), "validation_targets": int(validation.sum()),
        "test_targets": int(test.sum()), "validation_rmse_by_lead": {}, "models": {},
        "target_mean": float(y_mean), "target_scale": float(y_scale),
        "x_mean": x_mean.tolist(), "x_scale": x_scale.tolist(),
        "split_policy": {"train_end": train_end, "validation_end": validation_end,
                         "test_start": test_start, "test_end": test_end},
        "input_csv_sha256": hashlib.sha256(Path(csv_path).read_bytes()).hexdigest(),
    }
    models = {}
    for architecture in ("lstm", "cnn1d"):
        model = SequencePointModel(architecture, len(feature_cols), width, len(leads))
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        loader = DataLoader(TensorDataset(torch.from_numpy(train_x), torch.from_numpy(train_y)),
                            batch_size=batch_size, shuffle=True)
        for _ in range(epochs):
            model.train()
            for bx, by in loader:
                optimizer.zero_grad(set_to_none=True)
                loss = nn.functional.mse_loss(model(bx), by)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
        model.eval()
        with torch.no_grad():
            val_pred = model(torch.from_numpy(val_x)).numpy() * y_scale + y_mean
            test_pred = model(torch.from_numpy(test_x)).numpy() * y_scale + y_mean
        models[architecture] = (val_pred, test_pred)
        file_name = f"{architecture}.pt"
        path = output / file_name
        torch.save({"state_dict": model.state_dict(), "architecture": architecture,
                    "variables": len(feature_cols), "width": width, "horizons": len(leads)}, path)
        manifest["models"][architecture] = {"format": "torch", "file": file_name,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "validation_rmse_by_lead": [
                _mse_rmse(y[validation, h], val_pred[:, h]) for h in range(len(leads))],
            "test_rmse_by_lead": [_mse_rmse(y[test, h], test_pred[:, h]) for h in range(len(leads))],
            "persistence_validation_rmse_by_lead": [
                _mse_rmse(y[validation, h], baseline_val[:, h]) for h in range(len(leads))],
            "persistence_test_rmse_by_lead": [
                _mse_rmse(y[test, h], baseline_test[:, h]) for h in range(len(leads))],
        }

    try:
        from sklearn.ensemble import RandomForestRegressor
        from joblib import dump
    except ImportError as exc:
        raise RuntimeError("Install the optional classical extra: pip install -e '.[classical]'") from exc
    forest = RandomForestRegressor(n_estimators=random_forest_trees, min_samples_leaf=2,
                                   max_features=0.8, n_jobs=1, random_state=seed)
    forest.fit(train_x.reshape(len(train_x), -1), train_y)
    forest_val = forest.predict(val_x.reshape(len(val_x), -1)) * y_scale + y_mean
    forest_test = forest.predict(test_x.reshape(len(test_x), -1)) * y_scale + y_mean
    forest_path = output / "random_forest.joblib"
    dump(forest, forest_path)
    models["random_forest"] = (forest_val, forest_test)
    manifest["models"]["random_forest"] = {"format": "joblib", "file": forest_path.name,
        "sha256": hashlib.sha256(forest_path.read_bytes()).hexdigest(),
        "validation_rmse_by_lead": [_mse_rmse(y[validation, h], forest_val[:, h]) for h in range(len(leads))],
        "test_rmse_by_lead": [_mse_rmse(y[test, h], forest_test[:, h]) for h in range(len(leads))],
        "persistence_validation_rmse_by_lead": [_mse_rmse(y[validation, h], baseline_val[:, h]) for h in range(len(leads))],
        "persistence_test_rmse_by_lead": [_mse_rmse(y[test, h], baseline_test[:, h]) for h in range(len(leads))],
    }
    baseline_validation_rmse = [_mse_rmse(y[validation, h], baseline_val[:, h]) for h in range(len(leads))]
    baseline_test_rmse = [_mse_rmse(y[test, h], baseline_test[:, h]) for h in range(len(leads))]
    manifest["persistence"] = {"validation_rmse_by_lead": baseline_validation_rmse,
                               "test_rmse_by_lead": baseline_test_rmse}
    (output / "candidates.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def predict_candidate(features, model_dir: str, architecture: str, lead_steps: int) -> float:
    """Load a hash-verified candidate and forecast one configured lead."""
    directory = Path(model_dir)
    meta = json.loads((directory / "candidates.json").read_text())
    if architecture not in meta["models"]:
        raise ValueError(f"candidate {architecture} is not available")
    if lead_steps not in meta["lead_steps"]:
        raise ValueError(f"lead {lead_steps} is unavailable for {architecture}")
    model_meta = meta["models"][architecture]
    model_path = directory / model_meta["file"]
    if hashlib.sha256(model_path.read_bytes()).hexdigest() != model_meta["sha256"]:
        raise ValueError(f"{architecture} artifact hash mismatch")
    x = np.asarray(features, dtype=np.float32)
    if x.shape != (meta["lookback"], len(meta["feature_cols"])) or not np.isfinite(x).all():
        raise ValueError("feature window shape/value mismatch")
    x = (x - np.asarray(meta["x_mean"], dtype=np.float32)) / np.asarray(meta["x_scale"], dtype=np.float32)
    if model_meta["format"] == "torch":
        state = torch.load(model_path, map_location="cpu", weights_only=True)
        model = SequencePointModel(state["architecture"], state["variables"], state["width"], state["horizons"])
        model.load_state_dict(state["state_dict"])
        model.eval()
        with torch.no_grad():
            scaled = float(model(torch.from_numpy(x[None])).numpy()[0][meta["lead_steps"].index(lead_steps)])
    elif model_meta["format"] == "joblib":
        from joblib import load
        forest = load(model_path)
        scaled = float(forest.predict(x.reshape(1, -1))[0][meta["lead_steps"].index(lead_steps)])
    else:
        raise ValueError("unknown candidate format")
    point = scaled * float(meta["target_scale"]) + float(meta["target_mean"])
    return max(0.0, point) if meta["head"] in ("solar", "wind") else point
