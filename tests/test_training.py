"""Tests for training components."""

import numpy as np
import pytest
import torch
import torch.nn as nn

from hierarchical_demand_forecasting_with_reconciliation.models.model import (
    TemporalFusionTransformer,
)
from hierarchical_demand_forecasting_with_reconciliation.training.trainer import (
    ForecastingTrainer,
)


def test_trainer_initialization(sample_config, device):
    """Test trainer initialization."""
    model = TemporalFusionTransformer(
        history_length=30,
        prediction_horizon=7,
        hidden_size=32,
    )
    
    trainer = ForecastingTrainer(
        model=model,
        device=device,
        config=sample_config,
    )
    
    assert trainer.model is not None
    assert trainer.optimizer is not None
    assert trainer.device == device


def test_create_data_loaders(sample_sequences):
    """Test data loader creation."""
    sequences, targets = sample_sequences
    
    train_loader, val_loader = ForecastingTrainer.create_data_loaders(
        train_sequences=sequences[:40],
        train_targets=targets[:40],
        val_sequences=sequences[40:],
        val_targets=targets[40:],
        batch_size=16,
    )
    
    assert train_loader is not None
    assert val_loader is not None
    assert len(train_loader.dataset) == 40
    assert len(val_loader.dataset) == 10


def test_trainer_single_epoch(sample_config, sample_sequences, device):
    """Test single training epoch."""
    sequences, targets = sample_sequences
    
    model = TemporalFusionTransformer(
        history_length=30,
        prediction_horizon=7,
        hidden_size=32,
    )
    
    trainer = ForecastingTrainer(
        model=model,
        device=device,
        config=sample_config,
    )
    
    train_loader, _ = ForecastingTrainer.create_data_loaders(
        train_sequences=sequences,
        train_targets=targets,
        batch_size=16,
    )
    
    # Run one epoch
    initial_loss = trainer._train_epoch(train_loader, epoch=0)
    
    assert isinstance(initial_loss, float)
    assert initial_loss > 0


def test_trainer_checkpoint_saving(sample_config, sample_sequences, device, tmp_path):
    """Test checkpoint saving."""
    sequences, targets = sample_sequences
    
    # Update config with temporary checkpoint directory
    config = sample_config.copy()
    config["training"]["checkpoint_dir"] = str(tmp_path / "checkpoints")
    
    model = TemporalFusionTransformer(
        history_length=30,
        prediction_horizon=7,
        hidden_size=32,
    )
    
    trainer = ForecastingTrainer(
        model=model,
        device=device,
        config=config,
    )
    
    # Save checkpoint
    trainer._save_checkpoint(epoch=0, loss=1.0, is_best=True)
    
    checkpoint_path = tmp_path / "checkpoints" / "best_model.pt"
    assert checkpoint_path.exists()
