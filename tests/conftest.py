"""Pytest configuration and shared fixtures."""

import sys
from pathlib import Path

# Add src to path for imports
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / "src"))

import numpy as np
import pandas as pd
import pytest
import torch


@pytest.fixture
def sample_config():
    """Sample configuration for testing."""
    return {
        "data": {
            "num_stores": 2,
            "num_products_per_store": 5,
            "history_length": 30,
            "prediction_horizon": 7,
            "train_days": 100,
            "val_days": 20,
            "test_days": 7,
        },
        "model": {
            "base_forecaster": {
                "hidden_size": 32,
                "lstm_layers": 1,
                "attention_heads": 2,
                "dropout": 0.1,
            },
            "reconciliation": {
                "method": "mint",
                "covariance_type": "sample",
                "lambda_reg": 0.0001,
            },
        },
        "training": {
            "num_epochs": 2,
            "batch_size": 16,
            "learning_rate": 0.001,
            "patience": 5,
        },
        "seed": 42,
    }


@pytest.fixture
def sample_time_series_data():
    """Sample time series data for testing."""
    dates = pd.date_range(start="2021-01-01", periods=100, freq="D")
    
    data_list = []
    for store_id in range(2):
        for product_id in range(5):
            sales = np.random.randint(10, 50, size=100)
            df = pd.DataFrame({
                "date": dates,
                "store_id": f"store_{store_id}",
                "product_id": f"product_{product_id}",
                "sales": sales,
            })
            data_list.append(df)
    
    return pd.concat(data_list, ignore_index=True)


@pytest.fixture
def sample_sequences():
    """Sample sequences for testing."""
    np.random.seed(42)
    sequences = np.random.randn(50, 30)
    targets = np.random.randn(50, 7)
    return sequences, targets


@pytest.fixture
def device():
    """Device for testing."""
    return torch.device("cpu")


@pytest.fixture
def sample_summing_matrix():
    """Sample summing matrix for testing."""
    # For 2 stores, 5 products each = 10 bottom-level series
    # Hierarchy: 1 total + 2 stores + 10 products = 13 total series
    num_stores = 2
    num_products = 5
    num_bottom = num_stores * num_products
    num_total = 1 + num_stores + num_bottom
    
    S = np.zeros((num_total, num_bottom))
    
    # Total level
    S[0, :] = 1
    
    # Store level
    for i in range(num_stores):
        S[1 + i, i * num_products:(i + 1) * num_products] = 1
    
    # Bottom level
    S[1 + num_stores:, :] = np.eye(num_bottom)
    
    return S
