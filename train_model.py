"""Train the churn model and write local artifacts."""

from __future__ import annotations

import argparse

from ml_model import DATA_PATH, MODEL_PATH, train_and_save_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the customer churn prediction model.")
    parser.add_argument("--rows", type=int, default=1600, help="Number of synthetic customers to generate.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible training data.")
    args = parser.parse_args()

    result = train_and_save_model(size=args.rows, seed=args.seed)
    metrics = result.model["metrics"]
    print(f"Model saved to {MODEL_PATH}")
    print(f"Sample dataset saved to {DATA_PATH}")
    print(
        "Test metrics: "
        f"accuracy={metrics['accuracy']:.3f}, "
        f"precision={metrics['precision']:.3f}, "
        f"recall={metrics['recall']:.3f}, "
        f"f1={metrics['f1']:.3f}, "
        f"roc_auc={metrics['roc_auc']:.3f}"
    )


if __name__ == "__main__":
    main()
