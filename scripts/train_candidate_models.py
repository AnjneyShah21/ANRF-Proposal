"""Train LSTM, 1D CNN and Random Forest comparison models for GARA."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adaptivegrid.models.candidates import train_candidates


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv")
    parser.add_argument("--features", required=True, help="Comma-separated input feature names")
    parser.add_argument("--target", required=True)
    parser.add_argument("--head", choices=("solar", "wind", "net_load"), required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--lookback", type=int, default=30)
    parser.add_argument("--leads", default="1,7")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--trees", type=int, default=150)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--train-end", default="2023-12-31")
    parser.add_argument("--validation-end", default="2024-12-31")
    parser.add_argument("--test-start", default="2025-01-01")
    parser.add_argument("--test-end", default="2025-12-31")
    args = parser.parse_args()
    result = train_candidates(
        args.csv, args.output,
        feature_cols=[v.strip() for v in args.features.split(",")],
        target_col=args.target, head=args.head, lookback=args.lookback,
        leads=tuple(int(v) for v in args.leads.split(",")),
        train_end=args.train_end, validation_end=args.validation_end,
        test_start=args.test_start, test_end=args.test_end,
        epochs=args.epochs, width=args.width, batch_size=args.batch_size,
        random_forest_trees=args.trees, seed=args.seed,
    )
    print(json.dumps({"output": str(Path(args.output)), "models": result["models"],
                      "persistence": result["persistence"]}, indent=2))


if __name__ == "__main__":
    main()
