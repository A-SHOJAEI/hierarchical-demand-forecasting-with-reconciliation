"""Evaluation metrics for hierarchical time series forecasting."""

import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def compute_rmsse(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_train: np.ndarray,
    seasonality: int = 1,
) -> float:
    """
    Compute Root Mean Squared Scaled Error (RMSSE).

    RMSSE scales the RMSE by the in-sample MAE of the seasonal naive forecast.

    Args:
        y_true: True values of shape (n_samples,) or (n_series, n_samples).
        y_pred: Predicted values with same shape as y_true.
        y_train: Training data for computing scaling factor.
        seasonality: Seasonality period for naive forecast (1 for non-seasonal).

    Returns:
        RMSSE value.
    """
    # Ensure arrays are 2D
    if y_true.ndim == 1:
        y_true = y_true.reshape(1, -1)
        y_pred = y_pred.reshape(1, -1)
        y_train = y_train.reshape(1, -1)

    n_series = y_true.shape[0]
    rmsse_values = []

    for i in range(n_series):
        # Compute RMSE
        mse = np.mean((y_true[i] - y_pred[i]) ** 2)
        rmse = np.sqrt(mse)

        # Compute scaling factor (MAE of naive forecast on training data)
        if len(y_train[i]) > seasonality:
            naive_errors = np.abs(y_train[i][seasonality:] - y_train[i][:-seasonality])
            scale = np.mean(naive_errors)
        else:
            scale = 1.0

        # Avoid division by zero
        if scale < 1e-10:
            scale = 1.0

        rmsse_values.append(rmse / scale)

    return float(np.mean(rmsse_values))


def compute_wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Compute Weighted Absolute Percentage Error (WAPE).

    WAPE is the sum of absolute errors divided by sum of actuals.

    Args:
        y_true: True values.
        y_pred: Predicted values.

    Returns:
        WAPE value.
    """
    absolute_errors = np.abs(y_true - y_pred)
    sum_actuals = np.sum(np.abs(y_true))

    if sum_actuals < 1e-10:
        return 0.0

    wape = np.sum(absolute_errors) / sum_actuals
    return float(wape)


def compute_mase(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_train: np.ndarray,
    seasonality: int = 1,
) -> float:
    """
    Compute Mean Absolute Scaled Error (MASE).

    MASE scales the MAE by the in-sample MAE of the seasonal naive forecast.

    Args:
        y_true: True values.
        y_pred: Predicted values.
        y_train: Training data for computing scaling factor.
        seasonality: Seasonality period for naive forecast.

    Returns:
        MASE value.
    """
    # Ensure arrays are 2D
    if y_true.ndim == 1:
        y_true = y_true.reshape(1, -1)
        y_pred = y_pred.reshape(1, -1)
        y_train = y_train.reshape(1, -1)

    n_series = y_true.shape[0]
    mase_values = []

    for i in range(n_series):
        # Compute MAE
        mae = np.mean(np.abs(y_true[i] - y_pred[i]))

        # Compute scaling factor
        if len(y_train[i]) > seasonality:
            naive_errors = np.abs(y_train[i][seasonality:] - y_train[i][:-seasonality])
            scale = np.mean(naive_errors)
        else:
            scale = 1.0

        # Avoid division by zero
        if scale < 1e-10:
            scale = 1.0

        mase_values.append(mae / scale)

    return float(np.mean(mase_values))


def compute_coherence_violation_rate(
    forecasts: np.ndarray,
    summing_matrix: np.ndarray,
    tolerance: float = 1e-6,
) -> float:
    """
    Compute coherence violation rate for hierarchical forecasts.

    Checks if forecasts satisfy the hierarchical constraints:
    y_aggregated = S @ y_bottom

    Args:
        forecasts: Forecasts for all hierarchy levels of shape
            (n_total_series, prediction_horizon).
        summing_matrix: Summing matrix S.
        tolerance: Tolerance for numerical comparison.

    Returns:
        Violation rate (0.0 means fully coherent).
    """
    if forecasts.ndim == 1:
        forecasts = forecasts.reshape(-1, 1)

    n_total_series, horizon = forecasts.shape
    n_bottom = summing_matrix.shape[1]

    # Extract bottom-level forecasts
    bottom_forecasts = forecasts[-n_bottom:, :]

    # Reconstruct all levels from bottom using summing matrix
    reconstructed = summing_matrix @ bottom_forecasts

    # Compute violations
    violations = np.abs(forecasts - reconstructed) > tolerance
    violation_rate = np.mean(violations)

    return float(violation_rate)


class ForecastingMetrics:
    """
    Comprehensive metrics evaluator for hierarchical forecasting.

    Computes multiple metrics and tracks results across hierarchy levels.
    """

    def __init__(
        self,
        summing_matrix: Optional[np.ndarray] = None,
        seasonality: int = 7,
    ):
        """
        Initialize metrics evaluator.

        Args:
            summing_matrix: Summing matrix for coherence checking.
            seasonality: Seasonality period for scaled metrics.
        """
        self.summing_matrix = summing_matrix
        self.seasonality = seasonality
        self.results: Dict[str, float] = {}

        logger.info(f"Initialized ForecastingMetrics with seasonality={seasonality}")

    def evaluate(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_train: Optional[np.ndarray] = None,
        level_name: str = "overall",
    ) -> Dict[str, float]:
        """
        Evaluate forecasts with multiple metrics.

        Args:
            y_true: True values.
            y_pred: Predicted values.
            y_train: Training data (required for RMSSE and MASE).
            level_name: Name of hierarchy level being evaluated.

        Returns:
            Dictionary of metric names to values.
        """
        metrics = {}

        # WAPE (doesn't require training data)
        metrics["wape"] = compute_wape(y_true, y_pred)

        # RMSSE and MASE (require training data)
        if y_train is not None:
            metrics["rmsse"] = compute_rmsse(y_true, y_pred, y_train, self.seasonality)
            metrics["mase"] = compute_mase(y_true, y_pred, y_train, self.seasonality)

        # MAE and RMSE
        metrics["mae"] = float(np.mean(np.abs(y_true - y_pred)))
        metrics["rmse"] = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

        # Store results with level prefix
        for metric_name, value in metrics.items():
            key = f"{level_name}_{metric_name}" if level_name != "overall" else metric_name
            self.results[key] = value

        logger.info(f"Evaluated {level_name}: WAPE={metrics['wape']:.4f}")

        return metrics

    def evaluate_coherence(self, forecasts: np.ndarray) -> float:
        """
        Evaluate coherence of hierarchical forecasts.

        Args:
            forecasts: Forecasts for all hierarchy levels.

        Returns:
            Coherence violation rate.
        """
        if self.summing_matrix is None:
            logger.warning("Summing matrix not provided, skipping coherence evaluation")
            return 0.0

        violation_rate = compute_coherence_violation_rate(forecasts, self.summing_matrix)
        self.results["coherence_violation_rate"] = violation_rate

        logger.info(f"Coherence violation rate: {violation_rate:.6f}")

        return violation_rate

    def get_summary(self) -> pd.DataFrame:
        """
        Get summary of all computed metrics.

        Returns:
            DataFrame with metric names and values.
        """
        if not self.results:
            return pd.DataFrame(columns=["metric", "value"])

        df = pd.DataFrame(
            [
                {"metric": name, "value": value}
                for name, value in sorted(self.results.items())
            ]
        )

        return df

    def log_results(self) -> None:
        """Log all results to logger."""
        if not self.results:
            logger.warning("No results to log")
            return

        logger.info("=" * 60)
        logger.info("EVALUATION RESULTS")
        logger.info("=" * 60)

        for metric_name, value in sorted(self.results.items()):
            logger.info(f"{metric_name:.<40} {value:.6f}")

        logger.info("=" * 60)
