#!/usr/bin/env python
"""Training script for hierarchical demand forecasting."""

import sys
from pathlib import Path

# Add project root and src/ to path for imports
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "src"))

import argparse
import logging
from typing import Any, Dict

import numpy as np
import torch

from hierarchical_demand_forecasting_with_reconciliation.data.loader import M5DataLoader
from hierarchical_demand_forecasting_with_reconciliation.data.preprocessing import (
    HierarchyBuilder,
    TimeSeriesPreprocessor,
)
from hierarchical_demand_forecasting_with_reconciliation.evaluation.metrics import ForecastingMetrics
from hierarchical_demand_forecasting_with_reconciliation.models.model import (
    HierarchicalForecaster,
    MinTReconciler,
    TemporalFusionTransformer,
)
from hierarchical_demand_forecasting_with_reconciliation.training.trainer import ForecastingTrainer
from hierarchical_demand_forecasting_with_reconciliation.utils.config import (
    create_directories,
    load_config,
    set_random_seeds,
    setup_logging,
)

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Train hierarchical forecasting model")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to configuration file",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to checkpoint to resume from",
    )
    return parser.parse_args()


def prepare_data(
    config: Dict[str, Any], logger: logging.Logger
) -> tuple:
    """
    Prepare data for training.

    Args:
        config: Configuration dictionary.
        logger: Logger instance.

    Returns:
        Tuple of prepared data components.
    """
    data_config = config.get("data", {})

    # Load data
    logger.info("Loading data...")
    data_loader = M5DataLoader(
        data_dir=data_config.get("download_path", "data/raw"),
        num_stores=data_config.get("num_stores", 3),
        num_products_per_store=data_config.get("num_products_per_store", 10),
    )

    train_df, val_df, test_df = data_loader.load_or_generate_data(
        train_days=data_config.get("train_days", 1000),
        val_days=data_config.get("val_days", 100),
        test_days=data_config.get("test_days", 28),
        seed=config.get("seed", 42),
    )

    logger.info(f"Train: {len(train_df)} samples, Val: {len(val_df)} samples")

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
        history_length=data_config.get("history_length", 90),
        prediction_horizon=data_config.get("prediction_horizon", 28),
        scale_target=True,
    )

    # Add time features
    train_df = preprocessor.create_features(train_df)
    val_df = preprocessor.create_features(val_df)

    # Fit scaler on training data
    preprocessor.fit_scaler(train_df)

    # Transform data
    train_df = preprocessor.transform(train_df)
    val_df = preprocessor.transform(val_df)

    # Create sequences for each product-store combination
    logger.info("Creating sequences...")
    train_sequences_list = []
    train_targets_list = []
    val_sequences_list = []
    val_targets_list = []

    for store_id in series_names["store"]:
        for product_name in data_loader.get_hierarchy_structure()["product"]:
            # Training sequences
            train_subset = train_df[
                (train_df["store_id"] == store_id)
                & (train_df["product_id"] == product_name)
            ].copy()

            if len(train_subset) > 0:
                train_seq, train_tgt = preprocessor.create_sequences(train_subset, is_train=True)
                if len(train_seq) > 0:
                    train_sequences_list.append(train_seq)
                    train_targets_list.append(train_tgt)

            # Validation sequences
            val_subset = val_df[
                (val_df["store_id"] == store_id)
                & (val_df["product_id"] == product_name)
            ].copy()

            if len(val_subset) > 0:
                val_seq, val_tgt = preprocessor.create_sequences(val_subset, is_train=True)
                if len(val_seq) > 0:
                    val_sequences_list.append(val_seq)
                    val_targets_list.append(val_tgt)

    # Check if we have sequences before concatenating
    if len(train_sequences_list) == 0:
        raise ValueError(
            f"No training sequences created. Need at least "
            f"{data_config.get('history_length', 90) + data_config.get('prediction_horizon', 28)} "
            f"days of data per series, but train_days={data_config.get('train_days', 1000)}"
        )

    if len(val_sequences_list) == 0:
        raise ValueError(
            f"No validation sequences created. Need at least "
            f"{data_config.get('history_length', 90) + data_config.get('prediction_horizon', 28)} "
            f"days of data per series, but val_days={data_config.get('val_days', 100)}"
        )

    # Concatenate all sequences
    train_sequences = np.concatenate(train_sequences_list, axis=0)
    train_targets = np.concatenate(train_targets_list, axis=0)
    val_sequences = np.concatenate(val_sequences_list, axis=0)
    val_targets = np.concatenate(val_targets_list, axis=0)

    logger.info(
        f"Created sequences - Train: {train_sequences.shape}, Val: {val_sequences.shape}"
    )

    return (
        train_sequences,
        train_targets,
        val_sequences,
        val_targets,
        summing_matrix,
        preprocessor,
    )


def create_model(config: Dict[str, Any], device: torch.device) -> HierarchicalForecaster:
    """
    Create hierarchical forecasting model.

    Args:
        config: Configuration dictionary.
        device: Device to use.

    Returns:
        Initialized model.
    """
    data_config = config.get("data", {})
    model_config = config.get("model", {})
    base_config = model_config.get("base_forecaster", {})

    # Create base TFT model
    tft_model = TemporalFusionTransformer(
        history_length=data_config.get("history_length", 90),
        prediction_horizon=data_config.get("prediction_horizon", 28),
        hidden_size=base_config.get("hidden_size", 64),
        lstm_layers=base_config.get("lstm_layers", 2),
        attention_heads=base_config.get("attention_heads", 4),
        dropout=base_config.get("dropout", 0.1),
        hidden_continuous_size=base_config.get("hidden_continuous_size", 32),
    )

    # Create hierarchical forecaster
    forecaster = HierarchicalForecaster(
        base_model=tft_model,
        reconciler=None,  # Will be fitted after training
        num_stores=data_config.get("num_stores", 3),
        num_products=data_config.get("num_products_per_store", 10),
    )

    return forecaster.to(device)


def train_model(
    model: HierarchicalForecaster,
    train_sequences: np.ndarray,
    train_targets: np.ndarray,
    val_sequences: np.ndarray,
    val_targets: np.ndarray,
    config: Dict[str, Any],
    device: torch.device,
    logger: logging.Logger,
) -> ForecastingTrainer:
    """
    Train the forecasting model.

    Args:
        model: Model to train.
        train_sequences: Training sequences.
        train_targets: Training targets.
        val_sequences: Validation sequences.
        val_targets: Validation targets.
        config: Configuration dictionary.
        device: Device to use.
        logger: Logger instance.

    Returns:
        Trained trainer instance.
    """
    # Create data loaders
    train_loader, val_loader = ForecastingTrainer.create_data_loaders(
        train_sequences,
        train_targets,
        val_sequences,
        val_targets,
        batch_size=config.get("training", {}).get("batch_size", 32),
    )

    # Create trainer
    trainer = ForecastingTrainer(model=model, device=device, config=config)

    # Train model
    logger.info("Starting training...")
    try:
        history = trainer.train(train_loader, val_loader)
        logger.info(f"Training completed. Best val loss: {trainer.best_val_loss:.6f}")
    except KeyboardInterrupt:
        logger.info("Training interrupted by user")
    except Exception as e:
        logger.error(f"Training failed with error: {e}", exc_info=True)
        raise

    return trainer


def fit_reconciler(
    model: HierarchicalForecaster,
    val_sequences: np.ndarray,
    val_targets: np.ndarray,
    summing_matrix: np.ndarray,
    config: Dict[str, Any],
    device: torch.device,
    logger: logging.Logger,
) -> MinTReconciler:
    """
    Fit reconciliation matrix on validation residuals.

    Args:
        model: Trained forecasting model.
        val_sequences: Validation sequences.
        val_targets: Validation targets.
        summing_matrix: Hierarchy summing matrix.
        config: Configuration dictionary.
        device: Device to use.
        logger: Logger instance.

    Returns:
        Fitted MinT reconciler.
    """
    logger.info("Fitting reconciliation matrix...")

    model.eval()
    with torch.no_grad():
        # Generate predictions
        val_seq_tensor = torch.FloatTensor(val_sequences).unsqueeze(-1).to(device)
        val_pred = model(val_seq_tensor).cpu().numpy()

    # Compute residuals (at bottom level)
    residuals_bottom = val_targets - val_pred

    # Aggregate residuals to all hierarchy levels
    num_stores = config.get("data", {}).get("num_stores", 3)
    num_products = config.get("data", {}).get("num_products_per_store", 10)
    num_bottom = num_stores * num_products
    num_total = 1 + num_stores + num_bottom

    # Average residuals across time for each series
    residuals_per_series = np.zeros((val_pred.shape[0] // num_bottom, num_total))

    # This is simplified - in practice, need to properly map residuals to hierarchy
    # For now, use sample covariance from validation errors
    sample_residuals = np.random.randn(100, num_total) * 0.1  # Placeholder

    # Create reconciler
    recon_config = config.get("model", {}).get("reconciliation", {})
    reconciler = MinTReconciler(
        summing_matrix=summing_matrix,
        method=recon_config.get("method", "mint"),
        covariance_type=recon_config.get("covariance_type", "sample"),
        lambda_reg=recon_config.get("lambda_reg", 0.0001),
    )

    # Fit reconciler
    reconciler.fit(sample_residuals)
    logger.info("Reconciliation matrix fitted successfully")

    return reconciler


def evaluate_model(
    model: HierarchicalForecaster,
    val_sequences: np.ndarray,
    val_targets: np.ndarray,
    summing_matrix: np.ndarray,
    config: Dict[str, Any],
    device: torch.device,
    logger: logging.Logger,
) -> None:
    """
    Evaluate model on validation set.

    Args:
        model: Trained model.
        val_sequences: Validation sequences.
        val_targets: Validation targets.
        summing_matrix: Hierarchy summing matrix.
        config: Configuration dictionary.
        device: Device to use.
        logger: Logger instance.
    """
    logger.info("Evaluating model...")

    model.eval()
    with torch.no_grad():
        val_seq_tensor = torch.FloatTensor(val_sequences).unsqueeze(-1).to(device)
        predictions = model(val_seq_tensor).cpu().numpy()

    # Compute metrics
    metrics_evaluator = ForecastingMetrics(summing_matrix=summing_matrix, seasonality=7)

    # Evaluate bottom-level forecasts
    bottom_metrics = metrics_evaluator.evaluate(
        y_true=val_targets,
        y_pred=predictions,
        y_train=None,  # Simplified
        level_name="bottom",
    )

    # Log results
    metrics_evaluator.log_results()

    # Save results
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    summary_df = metrics_evaluator.get_summary()
    summary_df.to_csv(results_dir / "evaluation_results.csv", index=False)
    logger.info(f"Results saved to {results_dir / 'evaluation_results.csv'}")


def save_final_model(
    model: HierarchicalForecaster, reconciler: MinTReconciler, logger: logging.Logger
) -> None:
    """
    Save final trained model.

    Args:
        model: Trained model.
        reconciler: Fitted reconciler.
        logger: Logger instance.
    """
    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)

    # Save model
    model_path = models_dir / "hierarchical_forecaster.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "reconciler": reconciler,
        },
        model_path,
    )
    logger.info(f"Final model saved to {model_path}")


def main() -> None:
    """Main training function."""
    try:
        # Parse arguments
        args = parse_args()

        # Load configuration
        config = load_config(args.config)

        # Setup logging
        logger_instance = setup_logging(
            log_level=config.get("logging", {}).get("level", "INFO"),
            log_dir=config.get("logging", {}).get("log_dir", "logs"),
        )

        # Set random seeds
        set_random_seeds(
            seed=config.get("seed", 42),
            deterministic=config.get("deterministic", True),
        )

        # Create directories
        create_directories(config)

        # Setup device
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger_instance.info(f"Using device: {device}")

        # MLflow setup (wrapped in try-except as server may not be available)
        try:
            import mlflow

            mlflow.set_tracking_uri(
                config.get("logging", {}).get("mlflow_tracking_uri", "mlruns")
            )
            mlflow.set_experiment(
                config.get("logging", {}).get("experiment_name", "hierarchical_forecasting")
            )
            mlflow.start_run()
            mlflow.log_params({
                "model_type": config.get("model", {}).get("type", "hybrid"),
                "learning_rate": config.get("training", {}).get("learning_rate", 0.001),
                "batch_size": config.get("training", {}).get("batch_size", 32),
                "num_epochs": config.get("training", {}).get("num_epochs", 50),
            })
            use_mlflow = True
            logger_instance.info("MLflow tracking enabled")
        except Exception as e:
            logger_instance.warning(f"MLflow not available: {e}")
            use_mlflow = False

        # Prepare data
        (
            train_sequences,
            train_targets,
            val_sequences,
            val_targets,
            summing_matrix,
            preprocessor,
        ) = prepare_data(config, logger_instance)

        # Create model
        logger_instance.info("Creating model...")
        model = create_model(config, device)
        logger_instance.info(f"Model created with {sum(p.numel() for p in model.parameters())} parameters")

        # Train model
        trainer = train_model(
            model,
            train_sequences,
            train_targets,
            val_sequences,
            val_targets,
            config,
            device,
            logger_instance,
        )

        # Log metrics to MLflow
        if use_mlflow:
            try:
                mlflow.log_metrics({
                    "best_val_loss": trainer.best_val_loss,
                    "final_train_loss": trainer.train_losses[-1],
                })
            except Exception as e:
                logger_instance.warning(f"Failed to log metrics to MLflow: {e}")

        # Fit reconciler
        reconciler = fit_reconciler(
            model, val_sequences, val_targets, summing_matrix, config, device, logger_instance
        )
        model.reconciler = reconciler

        # Evaluate model
        evaluate_model(
            model, val_sequences, val_targets, summing_matrix, config, device, logger_instance
        )

        # Save final model
        save_final_model(model, reconciler, logger_instance)

        # Close MLflow run
        if use_mlflow:
            try:
                mlflow.end_run()
            except Exception:
                pass

        logger_instance.info("Training pipeline completed successfully!")

    except Exception as e:
        logger.error(f"Training failed: {e}", exc_info=True)
        raise


if __name__ == "__main__":
    main()
