"""Tests for data loading and preprocessing."""

import numpy as np
import pandas as pd
import pytest

from hierarchical_demand_forecasting_with_reconciliation.data.loader import M5DataLoader
from hierarchical_demand_forecasting_with_reconciliation.data.preprocessing import (
    HierarchyBuilder,
    TimeSeriesPreprocessor,
)


def test_m5_data_loader_initialization():
    """Test M5DataLoader initialization."""
    loader = M5DataLoader(num_stores=3, num_products_per_store=10)
    assert loader.num_stores == 3
    assert loader.num_products_per_store == 10


def test_m5_data_loader_generate_data():
    """Test synthetic data generation."""
    loader = M5DataLoader(num_stores=2, num_products_per_store=5)
    train_df, val_df, test_df = loader.load_or_generate_data(
        train_days=100, val_days=20, test_days=7, seed=42
    )
    
    assert len(train_df) > 0
    assert len(val_df) > 0
    assert len(test_df) > 0
    assert "date" in train_df.columns
    assert "store_id" in train_df.columns
    assert "product_id" in train_df.columns
    assert "sales" in train_df.columns


def test_hierarchy_builder_summing_matrix():
    """Test summing matrix construction."""
    hierarchy_structure = {
        "total": ["total"],
        "store": ["store_0", "store_1"],
        "product": ["product_0", "product_1", "product_2"],
    }
    
    builder = HierarchyBuilder(hierarchy_structure)
    S, series_names = builder.build_summing_matrix(num_stores=2, num_products=3)
    
    assert S.shape[0] == 1 + 2 + 6  # total + stores + products
    assert S.shape[1] == 6  # bottom level (2 stores * 3 products)
    assert "total" in series_names
    assert "store" in series_names
    assert "product" in series_names


def test_time_series_preprocessor_features(sample_time_series_data):
    """Test feature creation."""
    preprocessor = TimeSeriesPreprocessor(history_length=30, prediction_horizon=7)
    
    df_with_features = preprocessor.create_features(sample_time_series_data)
    
    assert "day_of_week" in df_with_features.columns
    assert "month" in df_with_features.columns
    assert "day_sin" in df_with_features.columns
    assert "day_cos" in df_with_features.columns


def test_time_series_preprocessor_sequences(sample_time_series_data):
    """Test sequence creation."""
    preprocessor = TimeSeriesPreprocessor(history_length=30, prediction_horizon=7)
    
    # Get single series
    single_series = sample_time_series_data[
        (sample_time_series_data["store_id"] == "store_0")
        & (sample_time_series_data["product_id"] == "product_0")
    ].copy()
    
    sequences, targets = preprocessor.create_sequences(single_series, is_train=True)
    
    assert sequences.shape[1] == 30  # history_length
    assert targets.shape[1] == 7  # prediction_horizon
    assert len(sequences) == len(targets)


def test_time_series_preprocessor_scaling(sample_time_series_data):
    """Test data scaling."""
    preprocessor = TimeSeriesPreprocessor(
        history_length=30, prediction_horizon=7, scale_target=True
    )
    
    preprocessor.fit_scaler(sample_time_series_data)
    transformed_df = preprocessor.transform(sample_time_series_data)
    
    assert "sales_scaled" in transformed_df.columns
    assert preprocessor.scaler is not None
