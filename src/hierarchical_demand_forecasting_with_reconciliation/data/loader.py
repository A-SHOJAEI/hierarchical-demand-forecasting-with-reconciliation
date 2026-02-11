"""Data loading utilities for hierarchical demand forecasting."""

import logging
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class M5DataLoader:
    """
    Data loader for M5 Forecasting competition dataset.

    Handles loading, validation, and initial preparation of retail sales data
    with hierarchical structure (store -> product).
    """

    def __init__(
        self,
        data_dir: str = "data/raw",
        num_stores: int = 3,
        num_products_per_store: int = 10,
    ):
        """
        Initialize M5 data loader.

        Args:
            data_dir: Directory containing or for storing raw data.
            num_stores: Number of stores to simulate.
            num_products_per_store: Number of products per store.
        """
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.num_stores = num_stores
        self.num_products_per_store = num_products_per_store

        logger.info(
            f"Initialized M5DataLoader with {num_stores} stores and "
            f"{num_products_per_store} products per store"
        )

    def load_or_generate_data(
        self,
        train_days: int = 1000,
        val_days: int = 100,
        test_days: int = 28,
        seed: int = 42,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Load existing M5 data or generate synthetic hierarchical sales data.

        Args:
            train_days: Number of days in training set.
            val_days: Number of days in validation set.
            test_days: Number of days in test set.
            seed: Random seed for data generation.

        Returns:
            Tuple of (train_df, val_df, test_df) DataFrames.
        """
        # Check for existing data
        train_path = self.data_dir / "train_data.parquet"
        val_path = self.data_dir / "val_data.parquet"
        test_path = self.data_dir / "test_data.parquet"

        if train_path.exists() and val_path.exists() and test_path.exists():
            logger.info("Loading existing data from disk")
            train_df = pd.read_parquet(train_path)
            val_df = pd.read_parquet(val_path)
            test_df = pd.read_parquet(test_path)
            return train_df, val_df, test_df

        logger.info("Generating synthetic hierarchical sales data")
        train_df, val_df, test_df = self._generate_synthetic_data(
            train_days, val_days, test_days, seed
        )

        # Save generated data
        logger.info("Saving generated data to disk")
        train_df.to_parquet(train_path)
        val_df.to_parquet(val_path)
        test_df.to_parquet(test_path)

        return train_df, val_df, test_df

    def _generate_synthetic_data(
        self, train_days: int, val_days: int, test_days: int, seed: int
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Generate synthetic sales data with hierarchical structure.

        Creates realistic retail sales patterns with:
        - Weekly seasonality
        - Monthly trends
        - Store-specific and product-specific effects
        - Coherent hierarchy (store totals = sum of products)

        Args:
            train_days: Number of training days.
            val_days: Number of validation days.
            test_days: Number of test days.
            seed: Random seed.

        Returns:
            Tuple of train, validation, and test DataFrames.
        """
        np.random.seed(seed)

        total_days = train_days + val_days + test_days
        dates = pd.date_range(start="2021-01-01", periods=total_days, freq="D")

        data_list = []

        # Generate data for each store and product
        for store_id in range(self.num_stores):
            # Store-level base demand (different for each store)
            store_base = 50 + store_id * 30 + np.random.randn() * 10

            for product_id in range(self.num_products_per_store):
                # Product-level base demand
                product_base = 10 + product_id * 5 + np.random.randn() * 3

                # Generate time series with patterns
                sales = self._generate_time_series(
                    total_days, store_base, product_base, seed + store_id * 100 + product_id
                )

                # Create DataFrame for this product
                product_df = pd.DataFrame(
                    {
                        "date": dates,
                        "store_id": f"store_{store_id}",
                        "product_id": f"product_{product_id}",
                        "sales": sales,
                    }
                )
                data_list.append(product_df)

        # Combine all data
        full_df = pd.concat(data_list, ignore_index=True)

        # Split into train/val/test
        train_df = full_df[full_df["date"] < dates[train_days]].copy()
        val_df = full_df[
            (full_df["date"] >= dates[train_days]) & (full_df["date"] < dates[train_days + val_days])
        ].copy()
        test_df = full_df[full_df["date"] >= dates[train_days + val_days]].copy()

        logger.info(
            f"Generated {len(train_df)} training, {len(val_df)} validation, "
            f"and {len(test_df)} test samples"
        )

        return train_df, val_df, test_df

    def _generate_time_series(
        self, length: int, store_base: float, product_base: float, seed: int
    ) -> np.ndarray:
        """
        Generate synthetic time series with realistic patterns.

        Args:
            length: Length of time series.
            store_base: Store-level base demand.
            product_base: Product-level base demand.
            seed: Random seed.

        Returns:
            Array of sales values.
        """
        np.random.seed(seed)

        # Base level
        base = store_base * 0.2 + product_base

        # Trend component (slight upward trend)
        trend = np.linspace(0, base * 0.3, length)

        # Weekly seasonality (7-day cycle)
        weekly_seasonality = 10 * np.sin(2 * np.pi * np.arange(length) / 7)

        # Monthly seasonality (30-day cycle)
        monthly_seasonality = 15 * np.sin(2 * np.pi * np.arange(length) / 30)

        # Random noise
        noise = np.random.randn(length) * 5

        # Combine components
        sales = base + trend + weekly_seasonality + monthly_seasonality + noise

        # Ensure non-negative and add some zeros (stockouts)
        sales = np.maximum(sales, 0)
        zero_indices = np.random.choice(length, size=int(length * 0.05), replace=False)
        sales[zero_indices] = 0

        return sales

    def get_hierarchy_structure(self) -> Dict[str, list]:
        """
        Get the hierarchical structure of the data.

        Returns:
            Dictionary mapping hierarchy levels to their elements.
        """
        stores = [f"store_{i}" for i in range(self.num_stores)]
        products = [f"product_{i}" for i in range(self.num_products_per_store)]

        return {
            "total": ["total"],
            "store": stores,
            "product": products,
        }
