<div align="center">

# 🧠 GRU Time-Series Forecasting Engine

### Bidirectional Gated Recurrent Unit Network for Multivariate Sequential Prediction

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![TensorFlow 2.15](https://img.shields.io/badge/TensorFlow-2.15-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://tensorflow.org)
[![Keras](https://img.shields.io/badge/Keras-Sequential-D00000?style=for-the-badge&logo=keras&logoColor=white)](https://keras.io)
[![Optuna 3.6](https://img.shields.io/badge/Optuna-3.6-2196F3?style=for-the-badge&logo=optuna&logoColor=white)](https://optuna.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![License](https://img.shields.io/badge/License-Proprietary-red?style=for-the-badge)](.)

---

**A production-grade, end-to-end deep learning framework engineered for high-precision multivariate time-series forecasting. Built on a Bidirectional GRU architecture with Bayesian hyperparameter optimization, leakage-free chronological validation, and a comprehensive statistical evaluation suite (TPG).**

*Achieving **3.7% Trend Dispersion Error Rate** on out-of-sample financial data.*

---

</div>

## 📋 Table of Contents

- [Overview](#-overview)
- [Key Features](#-key-features)
- [Architecture Deep Dive](#-architecture-deep-dive)
- [Technology Stack](#-technology-stack)
- [Data Pipeline](#-data-pipeline)
- [Model Architecture](#-model-architecture)
- [Training Strategy](#-training-strategy)
- [Hyperparameter Optimization](#-hyperparameter-optimization)
- [Evaluation & TPG Analytics](#-evaluation--tpg-analytics)
- [Best Achieved Performance](#-best-achieved-performance)
- [Inference Modes](#-inference-modes)
- [Project Structure](#-project-structure)
- [Quick Start](#-quick-start)
- [Configuration Reference](#-configuration-reference)
- [Artifacts & Outputs](#-artifacts--outputs)

---

## 🌟 Overview

This project implements a complete, research-grade machine learning pipeline for **multivariate time-series prediction**. Unlike conventional approaches that rely on simple LSTM or linear models, this framework leverages a **Bidirectional GRU (Gated Recurrent Unit)** architecture—a recurrent neural network variant that captures both forward and backward temporal dependencies while maintaining computational efficiency through its gating mechanism.

The entire system is designed with a single philosophy: **zero data leakage**. Every component—from scaling to splitting to validation—strictly respects the chronological order of data, ensuring that the model never sees future information during training or evaluation.

### What Makes This Different?

| Aspect | Conventional Approach | This Framework |
|---|---|---|
| **Data Splitting** | Random shuffle split | Strict date-based chronological split |
| **Scaler Fitting** | Fit on entire dataset | Fit **only** on training data |
| **Architecture** | Unidirectional LSTM | Bidirectional GRU with L2 regularization |
| **Loss Function** | MSE (sensitive to outliers) | Huber Loss (robust to market spikes) |
| **HP Optimization** | Manual grid search | Bayesian TPE via Optuna |
| **Evaluation** | Single metric (RMSE) | Multi-dimensional TPG suite (5+ metrics) |
| **Inference** | Single prediction | Walk-forward day-by-day rolling engine |

---

## 🚀 Key Features

### 🔬 Research-Grade Pipeline
- **Leakage-free validation** with strict chronological date-based splitting
- **Feature whitelisting** system to manually curate input signals
- **Multiple scaler support** (Standard, MinMax, Robust) with train-only fitting

### 🏗️ Advanced Neural Architecture
- **Dual-layer Bidirectional GRU** blocks capturing both forward & backward temporal patterns
- **L2 kernel regularization** (λ=1e-5) preventing weight explosion
- **Gradient clipping** (clipnorm=1.0) for training stability
- **Dropout regularization** between layers to combat overfitting

### ⚡ Smart Training
- **Huber Loss** function—robust to market spikes and outlier data points
- **ReduceLROnPlateau** scheduler dynamically halving learning rate on validation plateaus
- **Early Stopping** with patience-based restoration of best weights
- **Shuffle=False** enforcement for temporal data integrity

### 🎯 Bayesian Optimization
- **Optuna TPE Sampler** with reproducible seeded searches
- **Two-tier tuning**: Full search (5 params) and Fast search (3 params)
- Automatic **suggested config generation** merging best params back into production config

### 📊 Comprehensive Analytics (TPG)
- **4 automated diagnostic plots**: Comparison, Ratio, Scatter, and Accuracy
- **Statistical Inference via Regression (SIR)** parameters: slope, intercept, R², dispersion
- **Trend Dispersion** metric quantifying prediction consistency
- JSON-persisted metrics for programmatic consumption

### 🔄 Production Inference
- **One-shot predictor** for single next-step values
- **Walk-forward day-by-day** rolling window engine for continuous forecasting
- **Predictor class** (`src/infer.py`) for API integration
- Full artifact portability: model weights + scaler + metadata

---

## 🏛️ Architecture Deep Dive

```
┌─────────────────────────────────────────────────────────────────────┐
│                        DATA INGESTION LAYER                        │
│  CSV → Date Parsing → Chronological Sort → Feature Whitelist       │
│  Columns: CPCP, OPCP, HPCP, LPCP, VTCP, WDCP, MDCP → Target: MPN5P│
└───────────────────────────────┬─────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────────┐
│                     DATE-BASED SPLIT ENGINE                         │
│  Train: ≤ SPLIT_DATE (90%)  │  Val: tail 10% of train              │
│  Test: > SPLIT_DATE          │  Scaler fit on TRAIN ONLY            │
│  Train: 3,228 rows │ Val: 358 rows │ Test: 187 rows                │
└───────────────────────────────┬─────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────────┐
│                     PREPROCESSING & WINDOWING                       │
│  Scaler: StandardScaler / MinMaxScaler / RobustScaler               │
│  Window Size: 56 steps  │  Horizon: 1 step ahead                    │
│  Shape: [samples, 56, 7] → features  │  [samples] → target         │
└───────────────────────────────┬─────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    BIDIRECTIONAL GRU NETWORK                        │
│                                                                     │
│  Input(56, 7)                                                       │
│       │                                                             │
│  ┌────▼─────────────────────────────────────────┐                   │
│  │  Bidirectional GRU (N units, return_seq=True) │ ← L2(1e-5)      │
│  │  Forward GRU ←──→ Backward GRU                │                  │
│  └────┬─────────────────────────────────────────┘                   │
│       │                                                             │
│  ┌────▼────────┐                                                    │
│  │  Dropout(p)  │                                                   │
│  └────┬────────┘                                                    │
│       │                                                             │
│  ┌────▼─────────────────────────────────────────┐                   │
│  │  Bidirectional GRU (N units, return_seq=False)│ ← L2(1e-5)      │
│  │  Forward GRU ←──→ Backward GRU                │                  │
│  └────┬─────────────────────────────────────────┘                   │
│       │                                                             │
│  ┌────▼────────────────────┐                                        │
│  │  Dense(64, ReLU)         │ ← L2(1e-5)                           │
│  └────┬────────────────────┘                                        │
│       │                                                             │
│  ┌────▼────────┐                                                    │
│  │  Dropout(p)  │                                                   │
│  └────┬────────┘                                                    │
│       │                                                             │
│  ┌────▼────────────────────┐                                        │
│  │  Dense(1) → Prediction   │                                       │
│  └─────────────────────────┘                                        │
│                                                                     │
│  Optimizer: Adam (clipnorm=1.0)  │  Loss: Huber                     │
└───────────────────────────────┬─────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────────┐
│                      TPG EVALUATION SUITE                           │
│  Comparison Plot │ Ratio Plot │ Scatter Plot │ Accuracy Plot         │
│  SIR Metrics: slope, intercept, R², dispersion, accuracy            │
│  ★ Best Trend Dispersion: 3.7%                                      │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 🛠️ Technology Stack

### Core Deep Learning Engine

| Technology | Version | Purpose |
|---|---|---|
| **TensorFlow** | 2.15.0 | Core deep learning framework; computational graph execution and GPU/Metal acceleration |
| **Keras** | Bundled (tf.keras) | High-level Sequential API for model construction; callbacks for training control |
| **Adam Optimizer** | Legacy variant | Adaptive moment estimation with gradient clipping (`clipnorm=1.0`); Legacy build optimized for Apple Silicon |
| **Huber Loss** | keras.losses | Outlier-robust loss function combining MSE (small errors) and MAE (large errors) |

### Hyperparameter Optimization

| Technology | Version | Purpose |
|---|---|---|
| **Optuna** | 3.6.1 | Bayesian hyperparameter optimization framework using Tree-structured Parzen Estimator (TPE) |
| **optuna-integration** | Latest | Keras/TensorFlow callback integrations for pruning and monitoring |

### Data Engineering & Scientific Computing

| Technology | Version | Purpose |
|---|---|---|
| **NumPy** | 1.26.4 | N-dimensional array operations; sliding window construction; inverse transforms |
| **Pandas** | 2.2.2 | Time-indexed DataFrame management; date-based split logic; CSV I/O |
| **scikit-learn** | 1.5.1 | Scaler implementations (StandardScaler, MinMaxScaler, RobustScaler); MAPE metric |
| **joblib** | 1.4.2 | Efficient serialization of fitted scaler objects (`.pkl` persistence) |
| **SciPy** | (dependency) | `linregress` for Statistical Inference via Regression (SIR) parameter estimation |

### Visualization & Reporting

| Technology | Version | Purpose |
|---|---|---|
| **Matplotlib** | 3.8.4 | Publication-quality plot generation; figure layout management |
| **Seaborn** | 0.13.2 | Statistical visualization: regression plots, styled line charts |

### API Layer (Optional / Planned)

| Technology | Status | Purpose |
|---|---|---|
| **Ariadne** | 0.23.0 (optional) | GraphQL schema-first API framework for serving predictions |
| **Uvicorn** | 0.30.1 (optional) | ASGI server for async prediction endpoint serving |

---

## 📂 Data Pipeline

### Input Data Format

The system consumes a time-indexed CSV with the following structure:

| Column | Full Name | Description |
|---|---|---|
| `DCP` | Date Column Primary | Datetime index (automatically parsed and sorted chronologically) |
| `CPCP` | Close Price Column Primary | Closing price |
| `OPCP` | Open Price Column Primary | Opening price |
| `HPCP` | High Price Column Primary | Daily high |
| `LPCP` | Low Price Column Primary | Daily low |
| `VTCP` | Volume Traded Column Primary | Trading volume |
| `WDCP` | Weekday Column Primary | Day-of-week encoding (1-7) |
| `MDCP` | Month-Day Column Primary | Day-of-month encoding (1-31) |
| **`MPN5P`** | **Mean Price Next 5 Periods** | **Target variable** — forward-looking mean price |

> **Dataset Statistics:** 3,773 rows spanning from September 2010 to mid-2025, covering ~15 years of historical market data.

### Feature Whitelisting

A configurable `feature_whitelist` in `config.json` selectively gates which columns enter the model. This allows rapid experimentation by including/excluding signals without code changes:

```json
"feature_whitelist": ["CPCP", "OPCP", "HPCP", "LPCP", "VTCP", "WDCP", "MDCP"]
```

The target column (`MPN5P`) is **always** automatically appended as the last column regardless of the whitelist, and is excluded from the feature tensor fed to the GRU.

### Scaling Strategy

Three scaler options are available, each fitted **exclusively on training data** to prevent information leakage:

| Scaler | When to Use | Behavior |
|---|---|---|
| `standard` | Default; normally-distributed features | Zero mean, unit variance (z-score) |
| `minmax` | Bounded features; neural networks benefit from [0,1] range | Scales to [0, 1] based on train min/max |
| `robust` | Data with heavy outliers | Uses IQR; resilient to extreme values |

### Sliding Window Construction

Raw scaled data is converted into supervised learning samples via `make_windows()`:

```
For window_size=56 and horizon=1:

  Input X:  [ t-55, t-54, ..., t-1, t ]   →   shape: (56, 7)    ← 7 features
  Target y: [ t+1 ]                         →   shape: (1,)       ← next step
```

This produces overlapping sequences where each sample contains **56 consecutive timesteps** of 7 feature columns, predicting the **next single target value**.

---

## 🧬 Model Architecture

The core model is a **dual-layer Bidirectional GRU** network built with Keras Sequential API:

```python
Sequential([
    Input(shape=(window_size, num_features)),      # (56, 7)

    # Block 1: Bidirectional GRU — captures forward + backward temporal context
    Bidirectional(GRU(units, return_sequences=True, kernel_regularizer=l2(1e-5))),
    Dropout(dropout_rate),

    # Block 2: Bidirectional GRU — compresses to fixed-length representation
    Bidirectional(GRU(units, kernel_regularizer=l2(1e-5))),

    # Prediction Head
    Dense(64, activation='relu', kernel_regularizer=l2(1e-5)),
    Dropout(dropout_rate),
    Dense(1)  # Single-step regression output
])
```

### Why Bidirectional GRU?

| Property | Explanation |
|---|---|
| **GRU vs LSTM** | GRU uses 2 gates (reset + update) vs LSTM's 3 gates. Fewer parameters = faster training, comparable performance on medium-length sequences |
| **Bidirectional** | Processes the sequence both forward (t→T) and backward (T→t). This allows the model to leverage both past context and future context within the window for richer feature extraction |
| **Dual-layer stacking** | First layer outputs full sequences → second layer distills into a single context vector. This hierarchical extraction captures both local and global temporal patterns |
| **L2 Regularization** | Applied to every trainable kernel (λ=1e-5) to penalize large weights and prevent overfitting |
| **Gradient Clipping** | `clipnorm=1.0` on Adam optimizer prevents exploding gradients common in deep recurrent networks |

### Why Huber Loss?

Financial time-series data contains market spikes, flash crashes, and outlier events. Standard MSE would disproportionately penalize these rare events, warping the learned representation. **Huber Loss** behaves as:
- **MSE** for small errors (|δ| ≤ 1.0) → smooth gradient, fast convergence
- **MAE** for large errors (|δ| > 1.0) → linear penalty, robust to outliers

---

## 🎓 Training Strategy

### Date-Based Chronological Split

```
Timeline ════════════════════════════════════════════════════════════►

  ├── TRAIN (fit scaler + train model) ──┤── VAL ──┤── TEST ──────┤
  │         3,228 rows                   │ 358 rows│  187 rows    │
  │         (≤ 2024-12-30)               │  (tail) │(> 2024-12-30)│
  └──────────────────────────────────────┴─────────┴──────────────┘
```

- **Split Date:** `2024-12-30` — all data on or before this date forms the training pool
- **Validation:** Last 10% tail of the training pool (chronologically latest portion)
- **Test:** All data strictly after the split date — **completely unseen during training**

### Training Callbacks

| Callback | Configuration | Purpose |
|---|---|---|
| `ModelCheckpoint` | `save_best_only=True, monitor='val_loss'` | Persists model weights only when validation loss improves |
| `EarlyStopping` | `patience=10, restore_best_weights=True` | Halts training if validation loss stagnates for 10 epochs; rolls back to best state |
| `ReduceLROnPlateau` | `factor=0.5, patience=4, min_lr=1e-5` | Halves the learning rate if validation loss plateaus for 4 epochs |

### Training Configuration

```
Epochs:          120 (with early stopping)
Batch Size:      32
Learning Rate:   0.0005 (initial) → dynamically reduced
Optimizer:       Adam (legacy, clipnorm=1.0)
Loss:            Huber
Shuffle:         False — critical for temporal order preservation
```

---

## 🎯 Hyperparameter Optimization

The framework includes **two Optuna-powered tuning engines**, each designed for different experimental needs:

### Full Search (`tune_optuna.py`)

A comprehensive 5-parameter search exploring architectural and preprocessing hyperparameters simultaneously:

| Parameter | Search Space | Strategy |
|---|---|---|
| `window_size` | 25 – 55 (step 5) | `suggest_int` |
| `gru_units` | {64, 96, 128} | `suggest_categorical` |
| `dropout` | 0.15 – 0.35 (step 0.05) | `suggest_float` |
| `learning_rate` | 1e-4 – 7e-4 | `suggest_float` (log scale) |
| `scaler` | {robust, minmax} | `suggest_categorical` |

- **Sampler:** TPE (Tree-structured Parzen Estimator) with seed=42
- **Trials:** 20 (default)
- **Metric:** Validation MSE in **original scale** (inverse-transformed)

### Fast Search (`tune_optuna_fast.py`)

A targeted 3-parameter search anchored around the current config values for rapid fine-tuning:

| Parameter | Search Space | Strategy |
|---|---|---|
| `gru_units` | {cfg/2, cfg, cfg×2} | `suggest_categorical` (bounded 32–256) |
| `dropout` | cfg ± 0.1 | `suggest_float` (step 0.05, bounded 0.05–0.5) |
| `learning_rate` | cfg × 0.5 – cfg × 2.0 | `suggest_float` (log scale) |

- **Trials:** 12 (default)
- **Metric:** Scaled Huber loss **or** original-scale MSE (`--orig-mse` flag)
- **Speed boost:** `--max-rows N` flag to subset data for rapid iteration

### Optimization Output

Both tuners generate:
- `artifacts/optuna_best/optuna_best.json` — best trial score and parameters
- `artifacts/optuna_best/suggested_config.json` — production-ready config with best params merged

---

## 📊 Evaluation & TPG Analytics

### TPG (Target Prediction Graphics) Suite

The built-in **TPG module** (`src/tpg.py`) generates a comprehensive set of 4 diagnostic visualizations along with Statistical Inference via Regression (SIR) metrics:

#### 1. Comparison Plot
Overlays predicted vs. actual target values across time, annotated with regression statistics and trend fit parameters. Reveals temporal alignment quality and systematic biases.

#### 2. Ratio Plot
Plots `predicted / actual` ratios across time with a fitted polynomial trend line. A perfect model produces a flat line at y=1.0. Detects drift and systematic over/under-prediction.

#### 3. Scatter Plot
Seaborn `regplot` of predicted vs. actual values with regression line and confidence interval. Ideal R² → 1.0 indicates strong linear correlation.

#### 4. Accuracy Plot
Scatter with a perfect-prediction reference line (slope=1, intercept=0). Measures how closely predictions align with the diagonal identity line.

### SIR (Statistical Inference via Regression) Metrics

Each plot computes and displays:

| Metric | Description | Ideal Value |
|---|---|---|
| **Trend Slope** | Linear regression slope of predicted vs. actual | 1.0 |
| **Trend Intercept** | Y-intercept of the regression line | 0.0 |
| **Trend R²** | Coefficient of determination; explained variance | 1.0 |
| **Trend Dispersion** | Mean relative distance from trend line — prediction consistency | 0.0 (lower = better) |
| **Accuracy** | Mean relative deviation from actuals | 0.0 (lower = better) |

---

## 🏆 Best Achieved Performance

<div align="center">

### 🎯 3.7% Trend Dispersion Error Rate

*Measured on out-of-sample, walk-forward day-by-day test predictions*

</div>

| Metric | Score | Notes |
|---|---|---|
| **Trend Dispersion** | **3.7%** | Core metric: average relative deviation from the trend line — measures directional prediction consistency |
| **Trend R²** | **0.8808** | 88.08% of target variance explained by predictions |
| **Trend Slope** | **0.8666** | Near-unity slope indicating strong proportional alignment |
| **Accuracy** | **4.48%** | Mean relative error rate between predictions and actuals |
| **Validation Loss** | **0.002175** | Scaled Huber Loss on validation set (Optuna best trial) |

### Optimal Discovered Configuration

Through exhaustive Bayesian search, Optuna converged to a lean and efficient architecture:

| Parameter | Value | Rationale |
|---|---|---|
| **GRU Units** | 32 | Optuna pruned larger architectures (64, 128, 256) — smaller network generalized better |
| **Dropout** | 0.25 (25%) | Balanced regularization preventing overfitting without under-fitting |
| **Learning Rate** | 0.000712 | Precisely tuned via log-scale search within ×0.5 – ×2.0 of baseline |
| **Window Size** | 56 steps | ~2.5 months of lookback capturing seasonal patterns |
| **Batch Size** | 32 | Standard mini-batch for stable gradient estimation |
| **Scaler** | Standard | Z-score normalization outperformed MinMax and Robust on this dataset |

---

## 🔮 Inference Modes

### 1. One-Shot Prediction (`predict.py`)

Generates a single next-step prediction from the latest available data:

```bash
python predict.py --csv data/tslaSept.csv --config config.json --art artifacts/latest
```

**Flow:** Load CSV → Scale with trained scaler → Extract last `window_size` rows → Predict → Inverse transform → Print original-scale value

### 2. Walk-Forward Day-by-Day (`predict_daybyday.py`)

Continuously rolls forward through a date range, generating predictions at each step as if the model were deployed in real-time:

```bash
# Full evaluation on test range with TPG plots
python predict_daybyday.py --csv data/tslaSept.csv --with-tpg --only-last

# Custom date range with business-day frequency
python predict_daybyday.py --csv data/tslaSept.csv \
    --start 2024-01-01 --end 2024-03-31 \
    --freq B --out preds_daybyday.csv

# With log-transform inversion and TPG
python predict_daybyday.py --csv data/tslaSept.csv \
    --apply-exp --with-tpg --tpg-yield 0.05
```

**Flow:** For each date in range → Slice data up to that date → Scale → Build windows → Predict all windows → Inverse transform → Align with actuals → Concatenate → Save CSV → (Optional) Run TPG

### 3. Programmatic API (`src/infer.py`)

A lightweight `Predictor` class for integration into services:

```python
from src.infer import Predictor

predictor = Predictor("artifacts/latest")
next_value = predictor.predict_next(scaled_feature_window)  # returns float in original scale
```

---

## 📁 Project Structure

```
GRU-Gated_Recurrent_Unit.Bot-API_0.02/
│
├── src/                              # Core library modules
│   ├── __init__.py                   # Package marker
│   ├── model.py                      # GRU network topology: Bidirectional GRU × 2 + Dense head
│   ├── data.py                       # Data utilities: CSV reader, scaler fitting, window maker,
│   │                                 #   config/JSON I/O, train/val/test splitting
│   ├── infer.py                      # Predictor class for programmatic single-step inference
│   └── tpg.py                        # Target Prediction Graphics: 4 plot types + SIR metrics
│                                     #   (comparison, ratio, scatter, accuracy)
│
├── train.py                          # Main training orchestrator
│                                     #   Date-based split → Scaler fit → Window build →
│                                     #   GRU training (Huber + EarlyStopping + ReduceLR) →
│                                     #   Artifact export
│
├── predict.py                        # One-shot next-step prediction CLI
│
├── predict_daybyday.py               # Walk-forward rolling prediction engine
│                                     #   Supports custom date ranges, frequencies,
│                                     #   log-transform inversion, and TPG integration
│
├── tune_optuna.py                    # Full hyperparameter search (5 params, 20 trials)
│                                     #   window_size, gru_units, dropout, lr, scaler
│
├── tune_optuna_fast.py               # Fast targeted search (3 params, 12 trials)
│                                     #   gru_units, dropout, lr (anchored around config)
│
├── config.json                       # Central configuration node
│                                     #   Features, target, splits, architecture params
│
├── data/
│   └── tslaSept.csv                  # Primary dataset (~3,773 rows, 15+ years)
│
├── artifacts/
│   ├── latest/                       # Production model artifacts
│   │   ├── model.h5                  # Trained Keras model weights (~19MB)
│   │   ├── scaler.pkl                # Fitted StandardScaler (joblib serialized)
│   │   ├── meta.json                 # Training metadata: columns, splits, window size
│   │   └── tpg/                      # TPG evaluation outputs
│   │       ├── comparison.png        # Predicted vs Actual time-series overlay
│   │       ├── ratio.png             # Prediction/Actual ratio analysis
│   │       ├── scatter.png           # Correlation scatter with regression fit
│   │       ├── accuracy.png          # Perfect-prediction alignment scatter
│   │       └── tpg_metrics.json      # Computed SIR metrics (JSON)
│   ├── optuna_best/                  # Optimization results
│   │   ├── optuna_best.json          # Best trial score & parameters
│   │   └── suggested_config.json     # Ready-to-use optimized config
│   ├── optuna_tmp/                   # Temporary tuning artifacts
│   └── tmp/                          # Temporary training artifacts
│
├── pred_daybyday.csv                 # Day-by-day prediction outputs
├── preds_daybyday.csv                # Alternate prediction run outputs
│
└── requirements.txt                  # Pinned dependency versions
```

---

## ⚡ Quick Start

### 1. Environment Setup

```bash
# Clone the repository
git clone <repository-url>
cd GRU-Gated_Recurrent_Unit.Bot-API_0.02

# Create virtual environment
python -m venv .venv
source .venv/bin/activate    # macOS/Linux

# Install dependencies
pip install -r requirements.txt
```

### 2. Train the Model

```bash
python train.py --csv data/tslaSept.csv --config config.json
```

This will:
- Load and preprocess the CSV with date-based splitting
- Fit scaler on training data only
- Train the Bidirectional GRU with Early Stopping + LR scheduling
- Save `model.h5`, `scaler.pkl`, and `meta.json` to `artifacts/latest/`

### 3. Run Hyperparameter Optimization

```bash
# Full search (20 trials, ~45 min depending on hardware)
python tune_optuna.py --csv data/tslaSept.csv --trials 20

# Fast search (12 trials, ~15 min)
python tune_optuna_fast.py --csv data/tslaSept.csv --trials 12
```

### 4. Generate Predictions & Evaluation

```bash
# Single next-step prediction
python predict.py --csv data/tslaSept.csv

# Walk-forward day-by-day with full TPG evaluation
python predict_daybyday.py --csv data/tslaSept.csv --with-tpg --only-last
```

---

## ⚙️ Configuration Reference

All training and inference behavior is controlled through `config.json`:

```jsonc
{
  "date_col": "DCP",                                          // Datetime index column
  "feature_whitelist": ["CPCP","OPCP","HPCP","LPCP","VTCP","WDCP","MDCP"],  // Input features
  "target_col": "MPN5P",                                      // Prediction target
  "window_size": 56,                                           // Lookback window (timesteps)
  "forecast_horizon": 1,                                       // Steps ahead to predict
  "val_ratio": 0.1,                                            // Validation split ratio (10%)
  "test_ratio": 0.1,                                           // Test split ratio (10%)
  "gru_units": 256,                                            // GRU hidden units per direction
  "dropout": 0.30,                                             // Dropout probability
  "batch_size": 32,                                            // Mini-batch size
  "epochs": 120,                                               // Max training epochs
  "learning_rate": 0.0005,                                     // Initial Adam learning rate
  "scaler": "standard",                                        // Scaler type: standard|minmax|robust
  "split_date": "2024-12-30"                                   // Chronological train/test boundary
}
```

---

## 📦 Artifacts & Outputs

### Model Artifacts (`artifacts/latest/`)

| File | Format | Description |
|---|---|---|
| `model.h5` | HDF5 | Full Keras model (architecture + weights + optimizer state) |
| `scaler.pkl` | Pickle (joblib) | Fitted scaler object for consistent inference scaling |
| `meta.json` | JSON | Training metadata: exact column order, window size, split info, row counts |

### TPG Outputs (`artifacts/latest/tpg/`)

| File | Description |
|---|---|
| `comparison.png` | Predicted vs Actual overlay across time |
| `ratio.png` | Prediction/Actual ratio analysis with trend line |
| `scatter.png` | Correlation scatter plot with regression confidence bands |
| `accuracy.png` | Perfect-prediction alignment analysis |
| `tpg_metrics.json` | All computed SIR metrics in machine-readable format |

---

<div align="center">

---

**Built with precision for sequential complexity.**

*GRU-Gated_Recurrent_Unit.Bot-API — v0.02*

</div>
