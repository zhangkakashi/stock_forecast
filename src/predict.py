"""
Predict future stock prices using a trained model.

Uses an iterative (autoregressive) approach:
  1. Take the last SEQ_LEN rows of scaled data as the initial window.
  2. Feed the window into the model to get the next day's predicted Close.
  3. Build the next row by copying the last row and replacing Close (col 0)
     with the prediction (other features remain constant — a simplification).
  4. Slide the window forward and repeat for N days.
  5. Extract daily returns from the model's raw predictions, then replay
     them from the actual last closing price so the forecast starts
     from the real price and preserves the model's predicted trend.
"""
import numpy as np
import pandas as pd
import torch

from src.config import SEQ_LEN
from src.feature_engineering import load_scaler
from src.train import get_checkpoint_path


def predict_future(model, scaled_data: np.ndarray, num_features: int,
                   future_days: int, device, last_date: pd.Timestamp,
                   actual_last_close: float = None,
                   model_type: str = None, ticker: str = None):
    """
    Parameters
    ----------
    model             : trained model (LSTM / GRU / Transformer)
    scaled_data       : full scaled array, shape (N, F)
    num_features      : number of features F
    future_days       : how many trading days to predict
    device            : torch device
    last_date         : the last date in the historical data
    actual_last_close : real closing price on the last day (from raw data)
    model_type        : model architecture name
    ticker            : stock ticker symbol

    Returns
    -------
    future_dates  : list of pd.Timestamp for each predicted day
    future_prices : np.ndarray of predicted Close prices (original scale)
    """
    # Load best checkpoint
    checkpoint = get_checkpoint_path(model_type, ticker)
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    model.to(device)
    model.eval()

    scaler = load_scaler()

    # Start with the last SEQ_LEN rows as the context window
    window = scaled_data[-SEQ_LEN:].copy()  # shape (SEQ_LEN, F)

    predicted_scaled = []

    with torch.no_grad():
        for _ in range(future_days):
            # Convert window to tensor: (1, SEQ_LEN, F)
            x = torch.tensor(window, dtype=torch.float32).unsqueeze(0).to(device)
            pred = model(x).cpu().numpy().flatten()[0]  # scalar (scaled Close)
            predicted_scaled.append(pred)

            # Build next row: copy last row, replace Close (col 0) with prediction
            next_row = window[-1].copy()
            next_row[0] = pred
            # Slide window: drop first row, append new row
            window = np.vstack([window[1:], next_row.reshape(1, -1)])

    # ── Inverse-transform model's raw predictions ─────────────────────────
    predicted_scaled = np.array(predicted_scaled, dtype=np.float32)
    dummy = np.zeros((len(predicted_scaled), num_features), dtype=np.float32)
    dummy[:, 0] = predicted_scaled
    raw_future = scaler.inverse_transform(dummy)[:, 0]

    # ── Get the model's "base" price (last input's Close, inverse-transformed)
    #    This is what the model considers "today's price" in its own space
    dummy_base = np.zeros((1, num_features), dtype=np.float32)
    dummy_base[0, 0] = scaled_data[-1, 0]
    model_base_price = float(scaler.inverse_transform(dummy_base)[0, 0])

    # ── Extract daily returns from model prediction ───────────────────────
    #    r[i] = predicted[i] / previous - 1
    daily_returns = []
    prev = model_base_price
    for p in raw_future:
        r = (float(p) / prev) - 1.0 if prev != 0 else 0.0
        daily_returns.append(r)
        prev = float(p)

    # ── Replay returns starting from the REAL last closing price ──────────
    if actual_last_close is None:
        # Fallback: use model_base_price (same as old behaviour)
        actual_last_close = model_base_price

    mt = (model_type or "unknown").upper()
    print(f"[{mt}] Actual last close: ${actual_last_close:.2f}  |  "
          f"Model base: ${model_base_price:.2f}  |  "
          f"Gap: ${actual_last_close - model_base_price:+.2f}")

    future_prices = []
    price = actual_last_close
    for r in daily_returns:
        price = price * (1.0 + r)
        future_prices.append(price)
    future_prices = np.array(future_prices, dtype=np.float64)

    # Generate future business dates (trading days)
    future_dates = pd.bdate_range(start=last_date + pd.Timedelta(days=1),
                                  periods=future_days)

    return future_dates, future_prices

