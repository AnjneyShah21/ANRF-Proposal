"""Evaluate per-station ridge regression against simple baselines on a fixed holdout.

The model uses only generation/capacity observations available by issue time plus
calendar features known at the target date. It is an output-history baseline,
not weather-to-power forecasting. This NumPy implementation avoids adding a
new runtime dependency.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


DEFAULT_ALPHAS = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0)
LAGS = (0, 1, 6, 13, 29, 365)


def _rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(actual - predicted))))


def _features(values: np.ndarray, capacity: np.ndarray, dates: pd.Series, issue: int, lead: int) -> np.ndarray:
    target_idx = issue + lead
    lag_values = [values[issue - lag] for lag in LAGS]
    day = dates.iloc[target_idx].day_of_year
    angle = 2 * np.pi * (day - 1) / 365.25
    year = dates.iloc[target_idx].year
    return np.asarray([
        *lag_values,
        capacity[issue],
        np.sin(angle),
        np.cos(angle),
        year - 2020,
    ], dtype=np.float64)


def _fit_predict(x_train: np.ndarray, y_train: np.ndarray, x_other: np.ndarray, alpha: float) -> np.ndarray:
    mean = x_train.mean(axis=0)
    scale = x_train.std(axis=0)
    scale[scale < 1e-12] = 1.0
    train = (x_train - mean) / scale
    other = (x_other - mean) / scale
    train = np.column_stack((np.ones(len(train)), train))
    other = np.column_stack((np.ones(len(other)), other))
    penalty = np.eye(train.shape[1]) * alpha
    penalty[0, 0] = 0.0
    weights = np.linalg.solve(train.T @ train + penalty, train.T @ y_train)
    return other @ weights


def evaluate(csv_path: str, *, test_year: int = 2025, train_end: str = "2023-12-31",
             validation_end: str = "2024-12-31", alphas: tuple[float, ...] = DEFAULT_ALPHAS) -> list[dict]:
    frame = pd.read_csv(csv_path)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, errors="raise")
    train_cut = pd.Timestamp(train_end, tz="UTC")
    validation_cut = pd.Timestamp(validation_end, tz="UTC")
    rows: list[dict] = []
    for site_id, group in frame.sort_values("timestamp").groupby("site_id", sort=True):
        group = group.reset_index(drop=True)
        dates = group.timestamp
        generation = pd.to_numeric(group.generation_mu_day, errors="coerce").to_numpy(float)
        capacity = pd.to_numeric(group.capacity_mw, errors="coerce").to_numpy(float)
        for lead in (1, 7):
            features, targets, target_dates, issue_values, seasonal_values = [], [], [], [], []
            for issue in range(max(LAGS), len(group) - lead):
                target = issue + lead
                if not np.isfinite([generation[issue - lag] for lag in LAGS]).all():
                    continue
                if not np.isfinite(generation[target]) or not np.isfinite(capacity[issue]):
                    continue
                features.append(_features(generation, capacity, dates, issue, lead))
                targets.append(generation[target])
                target_dates.append(dates.iloc[target])
                issue_values.append(generation[issue])
                seasonal_values.append(generation[target - 365] if target >= 365 else np.nan)
            if not features:
                continue
            x = np.asarray(features)
            y = np.asarray(targets)
            target_dates = pd.DatetimeIndex(target_dates)
            train = target_dates <= train_cut
            validation = (target_dates > train_cut) & (target_dates <= validation_cut)
            test = target_dates.year == test_year
            if not train.any() or not validation.any() or not test.any():
                continue
            selected_alpha, selected_rmse = None, float("inf")
            for alpha in alphas:
                predicted = _fit_predict(x[train], y[train], x[validation], alpha)
                score = _rmse(y[validation], predicted)
                if score < selected_rmse:
                    selected_alpha, selected_rmse = alpha, score
            pred = _fit_predict(x[train], y[train], x[test], selected_alpha)
            actual = y[test]
            persistence = np.asarray(issue_values)[test]
            seasonal = np.asarray(seasonal_values)[test]
            seasonal_valid = np.isfinite(seasonal)
            model_seasonal_rmse = _rmse(actual[seasonal_valid], pred[seasonal_valid]) if seasonal_valid.any() else np.nan
            seasonal_rmse = _rmse(actual[seasonal_valid], seasonal[seasonal_valid]) if seasonal_valid.any() else np.nan
            persistence_rmse = _rmse(actual, persistence)
            model_rmse = _rmse(actual, pred)
            rows.append({
                "technology": "solar" if "solar" in Path(csv_path).stem else "wind" if "wind" in Path(csv_path).stem else "unknown",
                "site_id": site_id,
                "lead_days": lead,
                "n_train": int(train.sum()),
                "n_validation": int(validation.sum()),
                "n_test": int(test.sum()),
                "alpha": selected_alpha,
                "rmse": model_rmse,
                "persistence_rmse": persistence_rmse,
                "seasonal_naive_365d_rmse": seasonal_rmse,
                "skill_vs_persistence_percent": 100 * (persistence_rmse - model_rmse) / persistence_rmse if persistence_rmse else np.nan,
                "skill_vs_seasonal_naive_percent": 100 * (seasonal_rmse - model_seasonal_rmse) / seasonal_rmse if seasonal_rmse else np.nan,
            })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", help="Physics-screened station daily CSV")
    parser.add_argument("--test-year", type=int, default=2025)
    parser.add_argument("--train-end", default="2023-12-31")
    parser.add_argument("--validation-end", default="2024-12-31")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = evaluate(args.csv, test_year=args.test_year, train_end=args.train_end, validation_end=args.validation_end)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(result).to_csv(output, index=False)
    print(json.dumps({"output": str(output), "station_lead_rows": len(result)}, indent=2))


if __name__ == "__main__":
    main()
