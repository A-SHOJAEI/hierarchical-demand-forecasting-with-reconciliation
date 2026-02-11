"""Preprocessing utilities for hierarchical time series data."""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


class HierarchyBuilder:
    """
    Build and manage hierarchical structure for reconciliation.

    Creates summing matrix S that maps bottom-level forecasts to all levels
    in the hierarchy.
    """

    def __init__(self, hierarchy_structure: Dict[str, list]):
        """
        Initialize hierarchy builder.

        Args:
            hierarchy_structure: Dictionary defining hierarchy levels.
        """
        self.hierarchy_structure = hierarchy_structure
        self.summing_matrix: Optional[np.ndarray] = None
        self.level_mapping: Dict[str, int] = {}

        logger.info(f"Initialized HierarchyBuilder with structure: {hierarchy_structure}")

    def build_summing_matrix(
        self, num_stores: int, num_products: int
    ) -> Tuple[np.ndarray, Dict[str, List[str]]]:
        """
        Build summing matrix for hierarchical reconciliation.

        The summing matrix S maps bottom-level forecasts to all hierarchy levels:
        - Level 0: Total (1 series)
        - Level 1: Store totals (num_stores series)
        - Level 2: Store-Product combinations (num_stores * num_products series)

        Args:
            num_stores: Number of stores.
            num_products: Number of products per store.

        Returns:
            Tuple of (summing_matrix, series_names) where series_names maps
            each level to its series identifiers.
        """
        num_bottom = num_stores * num_products
        num_total_series = 1 + num_stores + num_bottom

        # Initialize summing matrix
        S = np.zeros((num_total_series, num_bottom))

        # Build series names
        series_names: Dict[str, List[str]] = {
            "total": ["total"],
            "store": [f"store_{i}" for i in range(num_stores)],
            "product": [
                f"store_{i}_product_{j}"
                for i in range(num_stores)
                for j in range(num_products)
            ],
        }

        current_row = 0

        # Total level (sum of all bottom-level series)
        S[current_row, :] = 1
        current_row += 1

        # Store level (sum of products within each store)
        for store_idx in range(num_stores):
            start_col = store_idx * num_products
            end_col = (store_idx + 1) * num_products
            S[current_row, start_col:end_col] = 1
            current_row += 1

        # Bottom level (identity mapping)
        S[current_row:, :] = np.eye(num_bottom)

        self.summing_matrix = S
        logger.info(f"Built summing matrix with shape {S.shape}")

        return S, series_names

    def get_summing_matrix(self) -> np.ndarray:
        """
        Get the summing matrix.

        Returns:
            Summing matrix S.

        Raises:
            ValueError: If summing matrix hasn't been built yet.
        """
        if self.summing_matrix is None:
            raise ValueError("Summing matrix not built. Call build_summing_matrix first.")
        return self.summing_matrix


class TimeSeriesPreprocessor:
    """
    Preprocess time series data for forecasting models.

    Handles feature engineering, scaling, and data formatting for
    PyTorch-based time series models.
    """

    def __init__(
        self,
        history_length: int = 90,
        prediction_horizon: int = 28,
        scale_target: bool = True,
    ):
        """
        Initialize time series preprocessor.

        Args:
            history_length: Number of historical time steps to use.
            prediction_horizon: Number of future time steps to predict.
            scale_target: Whether to scale target values.
        """
        self.history_length = history_length
        self.prediction_horizon = prediction_horizon
        self.scale_target = scale_target
        self.scaler: Optional[StandardScaler] = None

        logger.info(
            f"Initialized TimeSeriesPreprocessor with history={history_length}, "
            f"horizon={prediction_horizon}"
        )

    def create_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create time-based features from date column.

        Args:
            df: DataFrame with 'date' column.

        Returns:
            DataFrame with additional time features.
        """
        df = df.copy()

        if "date" not in df.columns:
            raise ValueError("DataFrame must have 'date' column")

        # Convert to datetime if needed
        if not pd.api.types.is_datetime64_any_dtype(df["date"]):
            df["date"] = pd.to_datetime(df["date"])

        # Extract time features
        df["day_of_week"] = df["date"].dt.dayofweek
        df["day_of_month"] = df["date"].dt.day
        df["month"] = df["date"].dt.month
        df["week_of_year"] = df["date"].dt.isocalendar().week
        df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

        # Cyclical encoding for day of week
        df["day_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
        df["day_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)

        # Cyclical encoding for month
        df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
        df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

        logger.debug(f"Created time features: {df.shape[1] - 1} features")

        return df

    def fit_scaler(self, train_df: pd.DataFrame) -> None:
        """
        Fit scaler on training data.

        Args:
            train_df: Training DataFrame with 'sales' column.
        """
        if not self.scale_target:
            logger.info("Skipping scaler fitting (scale_target=False)")
            return

        if "sales" not in train_df.columns:
            raise ValueError("DataFrame must have 'sales' column")

        self.scaler = StandardScaler()
        self.scaler.fit(train_df[["sales"]])
        logger.info("Fitted scaler on training data")

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Transform sales values using fitted scaler.

        Args:
            df: DataFrame with 'sales' column.

        Returns:
            DataFrame with scaled sales.
        """
        if not self.scale_target:
            return df

        if self.scaler is None:
            raise ValueError("Scaler not fitted. Call fit_scaler first.")

        df = df.copy()
        df["sales_scaled"] = self.scaler.transform(df[["sales"]])
        return df

    def inverse_transform(self, scaled_values: np.ndarray) -> np.ndarray:
        """
        Inverse transform scaled predictions back to original scale.

        Args:
            scaled_values: Scaled values to transform.

        Returns:
            Values in original scale.
        """
        if not self.scale_target or self.scaler is None:
            return scaled_values

        # Ensure 2D array
        if scaled_values.ndim == 1:
            scaled_values = scaled_values.reshape(-1, 1)

        return self.scaler.inverse_transform(scaled_values).flatten()

    def create_sequences(
        self, df: pd.DataFrame, is_train: bool = True
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Create input sequences for time series forecasting.

        Args:
            df: DataFrame with time-ordered sales data for a single series.
            is_train: Whether this is training data (includes targets).

        Returns:
            Tuple of (input_sequences, target_sequences) or (input_sequences, None).
        """
        if "sales" not in df.columns:
            raise ValueError("DataFrame must have 'sales' column")

        # Sort by date
        df = df.sort_values("date").reset_index(drop=True)

        # Use scaled values if available, otherwise use raw sales
        target_col = "sales_scaled" if "sales_scaled" in df.columns else "sales"
        values = df[target_col].values

        sequences = []
        targets = [] if is_train else None

        # Create overlapping sequences
        max_idx = len(values) - self.history_length
        if is_train:
            max_idx -= self.prediction_horizon

        for i in range(max_idx):
            seq = values[i : i + self.history_length]
            sequences.append(seq)

            if is_train and targets is not None:
                target = values[
                    i + self.history_length : i + self.history_length + self.prediction_horizon
                ]
                targets.append(target)

        sequences_array = np.array(sequences)
        targets_array = np.array(targets) if targets else None

        logger.debug(
            f"Created {len(sequences)} sequences with shape "
            f"{sequences_array.shape}"
        )

        return sequences_array, targets_array
