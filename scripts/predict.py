#!/usr/bin/env python
"""Inference script for hierarchical demand forecasting."""

import sys
from pathlib import Path

# Add project root and src/ to path for imports
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "src"))

import argparse
import logging

import numpy as np
import torch

from hierarchical_demand_forecasting_with_reconciliation.data.loader import M5DataLoader
from hierarchical_demand_forecasting_with_reconciliation.data.preprocessing import (
    HierarchyBuilder,
    TimeSeriesPreprocessor,
)
from hierarchical_demand_forecasting_with_reconciliation.utils.config import (
    load_config,
    setup_logging,
)

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Run inference with trained model")
    parser.add_argument(
        "--model",
        type=str,
        default="models/hierarchical_forecaster.pt",
        help="Path to trained model checkpoint",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to configuration file",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="results/predictions.csv",
        help="Path to save predictions",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=10,
        help="Number of sample predictions to generate",
    )
    return parser.parse_args()


def main():
    """Run inference on test data."""
    args = parse_args()

    # Setup logging
    setup_logging(logging.INFO, "logs")
    logger.info("Starting inference...")

    # Load configuration
    config = load_config(args.config)
    data_config = config.get("data", {})

    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # Load data for sample input
    logger.info("Loading sample data...")
    data_loader = M5DataLoader(
        data_dir=data_config.get("download_path", "data/raw"),
        num_stores=data_config.get("num_stores", 3),
        num_products_per_store=data_config.get("num_products_per_store", 10),
    )

    _, _, test_df = data_loader.load_or_generate_data(
        train_days=data_config.get("train_days", 1000),
        val_days=data_config.get("val_days", 150),
        test_days=data_config.get("test_days", 28),
        seed=config.get("seed", 42),
    )

    # Build hierarchy structure
    logger.info("Building hierarchy structure...")
    hierarchy_builder = HierarchyBuilder(data_loader.get_hierarchy_structure())
    summing_matrix, series_names = hierarchy_builder.build_summing_matrix(
        num_stores=data_config.get("num_stores", 3),
        num_products=data_config.get("num_products_per_store", 10),
    )

    # Preprocess time series
    logger.info("Preprocessing time series...")
    preprocessor = TimeSeriesPreprocessor(
        scaler_type=data_config.get("scaler", "standard")
    )

    # Group by series
    test_series = {}
    for series_id in test_df["series_id"].unique():
        series_data = test_df[test_df["series_id"] == series_id].sort_values("date")
        test_series[series_id] = series_data["value"].values

    # Prepare test sequences
    history_length = data_config.get("history_length", 90)
    prediction_horizon = data_config.get("prediction_horizon", 28)

    # Load trained model
    logger.info(f"Loading model from {args.model}")
    checkpoint = torch.load(args.model, map_location=device)

    # Extract model state
    model_state = checkpoint.get("model_state_dict", checkpoint)
    reconciler_state = checkpoint.get("reconciler_state_dict", None)

    # Recreate model architecture
    from hierarchical_demand_forecasting_with_reconciliation.models.model import (
        TemporalFusionTransformer,
        MinTReconciler,
    )

    model_config = config.get("model", {}).get("base_forecaster", {})
    input_size = 1

    model = TemporalFusionTransformer(
        input_size=input_size,
        hidden_size=model_config.get("hidden_size", 64),
        num_attention_heads=model_config.get("attention_heads", 4),
        lstm_layers=model_config.get("lstm_layers", 2),
        dropout=model_config.get("dropout", 0.1),
        output_size=prediction_horizon,
    )
    model.load_state_dict(model_state)
    model = model.to(device)
    model.eval()

    # Load reconciler if available
    reconciler = None
    if reconciler_state is not None:
        reconciler = MinTReconciler(summing_matrix)
        reconciler.reconciliation_matrix = reconciler_state["reconciliation_matrix"]
        logger.info("Loaded reconciliation matrix")

    # Generate predictions
    logger.info(f"Generating {args.num_samples} sample predictions...")
    predictions_list = []

    with torch.no_grad():
        for idx, series_id in enumerate(list(test_series.keys())[:args.num_samples]):
            series_data = test_series[series_id]

            # Take last history_length points as input
            if len(series_data) >= history_length:
                input_seq = series_data[-history_length:]

                # Prepare input tensor
                input_tensor = torch.FloatTensor(input_seq).unsqueeze(0).unsqueeze(-1).to(device)

                # Generate prediction
                prediction = model(input_tensor)
                pred_values = prediction.cpu().numpy().flatten()

                predictions_list.append({
                    'series_id': series_id,
                    'prediction': pred_values.tolist(),
                })

                logger.info(f"Predicted {series_id}: mean={pred_values.mean():.3f}, std={pred_values.std():.3f}")

    # Save predictions
    logger.info(f"Saving predictions to {args.output}")
    import pandas as pd

    # Flatten predictions for CSV
    rows = []
    for pred in predictions_list:
        for t, val in enumerate(pred['prediction']):
            rows.append({
                'series_id': pred['series_id'],
                'horizon': t + 1,
                'prediction': val,
            })

    pred_df = pd.DataFrame(rows)
    pred_df.to_csv(args.output, index=False)

    logger.info("Inference completed successfully!")
    logger.info(f"Generated predictions for {len(predictions_list)} series")
    logger.info(f"Total forecast points: {len(rows)}")


if __name__ == "__main__":
    main()
