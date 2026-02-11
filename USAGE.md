# Quick Start Guide

## Installation

```bash
# Clone or navigate to project directory
cd hierarchical-demand-forecasting-with-reconciliation

# Install dependencies
pip install -r requirements.txt
```

## Training

```bash
# Train with default configuration
python scripts/train.py

# Train with custom configuration
python scripts/train.py --config configs/custom.yaml
```

The training script will:
1. Generate synthetic hierarchical sales data (or load M5 dataset if available)
2. Build hierarchy summing matrix
3. Preprocess and create sequences
4. Train Temporal Fusion Transformer model
5. Fit MinT reconciliation matrix
6. Evaluate on validation set
7. Save best model to `models/hierarchical_forecaster.pt`
8. Log metrics to `mlruns/` (if MLflow is available)

## Evaluation

```bash
# Evaluate saved model
python scripts/evaluate.py --model models/hierarchical_forecaster.pt
```

## Testing

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=src --cov-report=html

# Run specific test file
pytest tests/test_model.py -v
```

## Configuration

Edit `configs/default.yaml` to customize:
- Data parameters (num_stores, num_products, history_length)
- Model architecture (hidden_size, lstm_layers, attention_heads)
- Training parameters (learning_rate, batch_size, num_epochs)
- Reconciliation method (mint, ols, wls_struct, wls_var)

## Project Structure

```
src/hierarchical_demand_forecasting_with_reconciliation/
├── data/           # Data loading and preprocessing
├── models/         # TFT, MinT reconciler, hierarchical forecaster
├── training/       # Training loop and utilities
├── evaluation/     # Metrics (RMSSE, WAPE, MASE, coherence)
└── utils/          # Configuration, logging, seeds
```

## Key Features

1. **Bottom-up Neural Forecasting**: TFT model with LSTM and attention
2. **Hierarchical Reconciliation**: MinT optimal reconciliation
3. **Multiple Reconciliation Methods**: OLS, WLS (structural), WLS (variance), MinT
4. **Comprehensive Metrics**: RMSSE, WAPE, MASE, coherence violation rate
5. **Production Ready**: Logging, checkpointing, early stopping, MLflow tracking

## Example Usage

```python
from hierarchical_demand_forecasting_with_reconciliation import (
    M5DataLoader,
    HierarchicalForecaster,
    TemporalFusionTransformer,
)

# Load data
loader = M5DataLoader(num_stores=3, num_products_per_store=10)
train_df, val_df, test_df = loader.load_or_generate_data()

# Create model
model = TemporalFusionTransformer(
    history_length=90,
    prediction_horizon=28,
    hidden_size=64,
)

# Train (see scripts/train.py for complete example)
```

## Troubleshooting

**CUDA out of memory**: Reduce `batch_size` in config
**Numerical instability**: Increase `lambda_reg` in reconciliation config
**Slow training**: Reduce `hidden_size` or `lstm_layers`

## License

MIT License - Copyright (c) 2026 Alireza Shojaei
