# 📈 Stock Price Prediction (LSTM / GRU / Transformer / Hybrid)

[中文版 README](README_CN.md)

A deep learning–based stock closing price prediction tool. Supports **LSTM, GRU, Transformer, and Hybrid (XGBoost+LSTM)** models, trained on Yahoo Finance historical data to forecast future N trading days' closing prices.

**Features:**
- 🚀 **Smart Caching** — Automatically skips training when data hasn't changed, delivering results in seconds
- 📊 **Single Comparison Chart** — All model predictions consolidated into one chart, showing only the last ~2 months of history + future forecast
- 📦 **Incremental Download** — Only fetches missing trading day data
- 🌲 **Hybrid Model** — XGBoost feature selection + residual correction, LSTM time-series prediction

---

## Project Structure

```
stock/
├── main.py                  # Main entry point, orchestrates the full pipeline
├── requirements.txt         # Python dependencies
├── README.md
├── data/                    # Auto-cached CSV data
├── outputs/                 # Model weights, scaler, visualization charts
└── src/
    ├── config.py            # Global configuration (hyperparameters, paths, etc.)
    ├── data_fetcher.py      # Data download & incremental caching
    ├── feature_engineering.py  # Technical indicators & MinMaxScaler
    ├── dataset.py           # PyTorch Dataset / DataLoader
    ├── model.py             # LSTM / GRU / Transformer / Hybrid model definitions
    ├── hybrid_model.py      # Hybrid (XGBoost + LSTM) model
    ├── train.py             # Training loop (early stopping + LR scheduling)
    ├── evaluate.py          # Test set evaluation (RMSE / MAE / MAPE)
    ├── predict.py           # Future N-day autoregressive prediction
    └── visualize.py         # Visualization (historical vs predicted / future forecast)
```

---

## Environment Setup

### 1. Install Python

Requires **Python 3.10+**.

### 2. Create a Virtual Environment (Recommended)

```bash
python -m venv venv

# Windows PowerShell
.\venv\Scripts\Activate.ps1

# Linux / macOS
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

Dependency list:

| Package | Purpose |
|---|---|
| `yfinance` | Download stock data from Yahoo Finance |
| `torch` | PyTorch deep learning framework |
| `numpy` | Numerical computation |
| `pandas` | Data processing |
| `scikit-learn` | MinMaxScaler, evaluation metrics |
| `matplotlib` | Visualization / charting |
| `ta` | Technical indicator calculation (RSI, MACD, Bollinger Bands, etc.) |
| `xgboost` | XGBoost gradient boosted trees (feature selection layer for Hybrid model) |

---

## Quick Start

### Default Run (SPY, 2015 to today, all models, predict next 10 days)

```bash
python main.py
```

> When `--model` is not specified, **all models run by default** (LSTM, GRU, Transformer, Hybrid), training, evaluating, and predicting sequentially, then generating a single comparison chart.

### List Supported Models

```bash
python main.py --list_models
```

### Specify a Single Model

```bash
python main.py --model lstm           # LSTM only
python main.py --model gru            # GRU only
python main.py --model transformer    # Transformer only
python main.py --model hybrid         # Hybrid (XGBoost+LSTM) only
```

### Run All Models (Explicit)

```bash
python main.py --model all
```

### Specify a Stock Ticker

```bash
python main.py --ticker AAPL
python main.py --ticker TSLA
python main.py --ticker MSFT
```

### Specify a Date Range

```bash
python main.py --ticker AAPL --start 2018-01-01 --end 2025-03-07
```

### Specify Number of Future Prediction Days

```bash
python main.py --ticker AAPL --future_days 20
```

### Skip Future Prediction

```bash
python main.py --future_days 0
```

### Full Example

```bash
python main.py --ticker AAPL --model transformer --start 2015-01-01 --end 2025-03-07 --future_days 15
```

---

## Command-Line Arguments

| Argument | Type | Default | Description |
|---|---|---|---|
| `--ticker` | str | `SPY` | Stock ticker symbol (Yahoo Finance format) |
| `--model` | str | `all` | Model algorithm: `lstm`, `gru`, `transformer`, `hybrid`, `all` (run all) |
| `--start` | str | `2015-01-01` | Historical data start date |
| `--end` | str | Today | Historical data end date |
| `--future_days` | int | `10` | Number of future trading days to predict; set to 0 to skip |
| `--list_models` | flag | — | List all supported models and exit |

---

## Model Algorithm Comparison

| Model | Description | Characteristics |
|---|---|---|
| **LSTM** | Long Short-Term Memory | Classic RNN variant, excels at time series, uses forget gates for long-term memory |
| **GRU** | Gated Recurrent Unit | Fewer parameters than LSTM, faster training, generally comparable performance |
| **Transformer** | Self-Attention Mechanism | Parallel computation, directly models dependencies between any time steps |
| **Hybrid** | XGBoost + LSTM | XGBoost feature selection + residual correction → LSTM time-series prediction, combines static features and temporal patterns |

> Model weights for different models and tickers are saved separately as `outputs/{TICKER}_best_{model}.pt`, without overwriting each other.

---

## Execution Flow

When the program runs, it completes the following steps in order:

1. **Download Data** — Fetches OHLCV data from Yahoo Finance, auto-caches to `data/{TICKER}.csv`. On subsequent runs, only missing dates are incrementally downloaded.
2. **Feature Engineering** — Computes technical indicators (SMA, EMA, RSI, MACD, Bollinger Bands, ATR, OBV), then normalizes with MinMaxScaler.
3. **Build Dataset** — Splits into 70% / 15% / 15% for train / validation / test sets, with a look-back window of 60 trading days.
4. **Train Models** — Trains the selected model(s) sequentially. If data hasn't changed and a checkpoint exists, **training is automatically skipped**.
5. **Evaluate Models** — Computes RMSE, MAE, MAPE on the test set.
6. **Future Prediction** — Uses autoregressive approach to predict closing prices for the next N days.
7. **Generate Chart** — Produces **one combined chart** showing the last ~2 months of historical prices + all models' future predictions, and prints a comparison table in the terminal.

---

## Output Files

After completion, the following files are generated in the `outputs/` directory:

| File | Description |
|---|---|
| `{TICKER}_best_{model}.pt` | Model weights (saved separately per ticker + algorithm) |
| `{TICKER}_best_{model}.meta.json` | Training data fingerprint, used to determine if retraining is needed |
| `scaler.pkl` | MinMaxScaler, used for inverse normalization to restore real prices |
| `{TICKER}_forecast.png` | Last ~2 months of history + all models' future prediction comparison chart |

---

## Model Configuration

Hyperparameters can be modified in `src/config.py`:

| Parameter | Default | Description |
|---|---|---|
| `MODEL_TYPE` | `lstm` | Model architecture (`lstm` / `gru` / `transformer`) |
| `SEQ_LEN` | 60 | Look-back window length (trading days) |
| `HIDDEN_SIZE` | 128 | LSTM hidden layer dimension |
| `NUM_LAYERS` | 2 | Number of LSTM layers |
| `DROPOUT` | 0.2 | Dropout rate |
| `BATCH_SIZE` | 64 | Training batch size |
| `LR` | 0.001 | Learning rate |
| `EPOCHS` | 100 | Maximum training epochs |
| `PATIENCE` | 15 | Early stopping patience |
| `TRAIN_RATIO` | 0.70 | Training set ratio |
| `VAL_RATIO` | 0.15 | Validation set ratio |

---

## ⚠️ Disclaimer

- This project is for **learning and research purposes only**.
- LSTM model future predictions suffer from **error accumulation** — the more days predicted, the larger the deviation.
- **This does not constitute investment advice**. Do not make actual trades based on prediction results.
