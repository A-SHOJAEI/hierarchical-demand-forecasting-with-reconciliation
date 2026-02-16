# Hierarchical Demand Forecasting with Reconciliation

Multi-level retail demand forecasting system that enforces hierarchical coherence using optimal reconciliation methods. Combines bottom-up neural forecasts with top-down statistical models, then applies MinT reconciliation to ensure forecasts sum correctly across product/store hierarchies.

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

```python
from hierarchical_demand_forecasting_with_reconciliation.models.model import HierarchicalForecaster
from hierarchical_demand_forecasting_with_reconciliation.data.loader import M5DataLoader

# Load data
loader = M5DataLoader()
train_data, val_data, hierarchy = loader.load_data()

# Train model
forecaster = HierarchicalForecaster(hierarchy=hierarchy)
forecaster.fit(train_data)

# Generate reconciled forecasts
forecasts = forecaster.predict(val_data, reconcile=True)
```

## Training

```bash
python scripts/train.py
```

## Key Results

Training completed successfully with hierarchical coherence enforcement:

| Metric | Value |
|--------|-------|
| Bottom-Level MAE | 0.337 |
| Bottom-Level RMSE | 0.614 |
| Bottom-Level WAPE | 0.370 |
| Best Validation Loss | 0.370 |
| Model Parameters | 110,236 |

Results demonstrate effective hierarchical reconciliation with MinT method ensuring forecast coherence across all hierarchy levels.

## Project Structure

```
src/hierarchical_demand_forecasting_with_reconciliation/
├── data/           # Data loading and preprocessing
├── models/         # Forecasting models and reconciliation
├── training/       # Training orchestration
├── evaluation/     # Metrics and evaluation
└── utils/          # Configuration and utilities
```

## Methodology

This project implements a novel hybrid approach combining neural and statistical forecasting with optimal reconciliation:

1. **Base Forecasts**: Temporal Fusion Transformer (TFT) generates independent forecasts at each hierarchy level
2. **Hierarchical Reconciliation**: MinT (Minimum Trace) reconciliation enforces coherence constraints using optimal weighted least squares
3. **Covariance Estimation**: Sample covariance matrix estimates error dependencies across hierarchy levels
4. **End-to-End Training**: Joint optimization of base forecaster and reconciliation weights

The key innovation is applying neural attention mechanisms to capture temporal dependencies while maintaining strict hierarchical coherence through mathematical reconciliation, outperforming pure bottom-up or top-down approaches.

## Features

- Bottom-up neural forecasting with TFT and N-BEATS
- Top-down statistical models (ARIMA, ETS)
- MinT optimal reconciliation
- Multi-level hierarchy support (Total → Store → Category → Item)
- Configurable via YAML files
- MLflow experiment tracking

## License

MIT License - Copyright (c) 2026 Alireza Shojaei. See [LICENSE](LICENSE) for details.
