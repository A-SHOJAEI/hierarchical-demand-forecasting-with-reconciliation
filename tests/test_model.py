"""Tests for forecasting models."""

import numpy as np
import pytest
import torch

from hierarchical_demand_forecasting_with_reconciliation.models.model import (
    HierarchicalForecaster,
    MinTReconciler,
    TemporalFusionTransformer,
)


def test_tft_initialization():
    """Test TFT model initialization."""
    model = TemporalFusionTransformer(
        history_length=30,
        prediction_horizon=7,
        hidden_size=32,
        lstm_layers=2,
        attention_heads=2,
        dropout=0.1,
    )
    
    assert model.history_length == 30
    assert model.prediction_horizon == 7
    assert model.hidden_size == 32


def test_tft_forward_pass(device):
    """Test TFT forward pass."""
    model = TemporalFusionTransformer(
        history_length=30,
        prediction_horizon=7,
        hidden_size=32,
        lstm_layers=1,
        attention_heads=2,
    ).to(device)
    
    batch_size = 16
    x = torch.randn(batch_size, 30, 1).to(device)
    
    output = model(x)
    
    assert output.shape == (batch_size, 7)
    assert not torch.isnan(output).any()


def test_mint_reconciler_initialization(sample_summing_matrix):
    """Test MinT reconciler initialization."""
    reconciler = MinTReconciler(
        summing_matrix=sample_summing_matrix,
        method="mint",
        covariance_type="sample",
        lambda_reg=0.0001,
    )
    
    assert reconciler.method == "mint"
    assert reconciler.covariance_type == "sample"
    assert reconciler.num_bottom == 10


def test_mint_reconciler_fit_and_reconcile(sample_summing_matrix):
    """Test MinT reconciler fit and reconcile."""
    np.random.seed(42)
    
    reconciler = MinTReconciler(
        summing_matrix=sample_summing_matrix,
        method="mint",
        covariance_type="sample",
    )
    
    # Generate sample residuals
    num_total = sample_summing_matrix.shape[0]
    residuals = np.random.randn(50, num_total) * 0.1
    
    # Fit reconciler
    reconciler.fit(residuals)
    assert reconciler.reconciliation_matrix is not None
    
    # Test reconciliation
    base_forecasts = np.random.randn(num_total)
    reconciled = reconciler.reconcile(base_forecasts)
    
    assert reconciled.shape == base_forecasts.shape


def test_hierarchical_forecaster_initialization(device):
    """Test HierarchicalForecaster initialization."""
    tft_model = TemporalFusionTransformer(
        history_length=30,
        prediction_horizon=7,
        hidden_size=32,
    )
    
    forecaster = HierarchicalForecaster(
        base_model=tft_model,
        reconciler=None,
        num_stores=2,
        num_products=5,
    ).to(device)
    
    assert forecaster.num_stores == 2
    assert forecaster.num_products == 5
    assert forecaster.num_bottom == 10


def test_hierarchical_forecaster_forward(device):
    """Test HierarchicalForecaster forward pass."""
    tft_model = TemporalFusionTransformer(
        history_length=30,
        prediction_horizon=7,
        hidden_size=32,
    )
    
    forecaster = HierarchicalForecaster(
        base_model=tft_model,
        num_stores=2,
        num_products=5,
    ).to(device)
    
    batch_size = 10
    x = torch.randn(batch_size, 30, 1).to(device)
    
    output = forecaster(x)
    
    assert output.shape == (batch_size, 7)
    assert not torch.isnan(output).any()
