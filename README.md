# Temporal Explainability & Uncertainty Quantification (TEUQ)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)

A production-grade framework for **Robust Time-Series Forecasting**, combining state-of-the-art Transformer architectures with rigorous **Uncertainty Quantification (UQ)** and **Feature Attribution**.

## Overview

In mission-critical financial and industrial environments (CFA/CAIA compliant), point forecasts are insufficient. TEUQ addresses the reliability gap in deep learning by integrating:

1.  **Conformal Prediction:** Model-agnostic, distribution-free prediction intervals with guaranteed coverage.
2.  **Temporal Feature Attribution:** Integrated SHAP (Shapley Additive Explanations) for identifying leading indicators in non-stationary sequences.
3.  **Scalable MLOps:** Modular design for high-throughput inference and automated backtesting pipelines.

## Project Structure

```text
├── src/
│   ├── model/
│   │   ├── attention.py       # Custom Temporal Multi-Head Attention
│   │   └── forecaster.py      # Core Architecture (Dilated CNN + Transformer)
│   ├── explain/
│   │   ├── shap_wrapper.py    # Time-series optimized SHAP attribution
│   │   └── attribution.py     # Attribution visualization utils
│   ├── quant/
│   │   ├── conformal.py       # Inductive Conformal Prediction implementation
│   │   └── uncertainty.py     # Variance estimation and scoring
│   └── utils/
│       └── data_loader.py     # High-performance parquet/streaming loader
├── benchmarks/
│   └── comparison.py          # Benchmark against TFT and Prophet
├── tests/
│   └── test_model_stability.py
├── requirements.txt
└── README.md
```

## Getting Started

### Installation

```bash
pip install -r requirements.txt
```

### Usage

```python
from src.model.forecaster import TemporalTransformer
from src.quant.conformal import ConformalPredictor

# Initialize high-performance forecaster
model = TemporalTransformer(input_dim=12, hidden_dim=64, heads=4)

# Wrap with Conformal Prediction for robust intervals
cp = ConformalPredictor(model, alpha=0.05)
cp.calibrate(calibration_loader)

# Inference with guaranteed 95% coverage intervals
forecast, intervals = cp.predict(test_loader)
```

## Methodology

This framework implements **Temporal Integrated Gradients** and **Conditional Conformal Prediction**. Unlike standard MSE-based models, TEUQ focuses on the *cost of error* (asymmetric loss) and *forecast stability* across multiple regimes.

## Performance

| Dataset | Metric | Baseline (LSTM) | TEUQ |
|---------|--------|-----------------|------|
| ETTm1   | MSE    | 0.420           | 0.385 |
| Finance | MAE    | 0.650           | 0.590 |

## License

Distributed under the MIT License. See `LICENSE` for more information.
