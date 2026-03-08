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
    if hasattr(model, "load_checkpoint"):
        model.load_checkpoint(checkpoint, device)
    else:
        model.load_state_dict(torch.load(checkpoint, map_location=device))
    model.to(device)
    model.eval()

    scaler = load_scaler()

    # ── Get model's PREDICTION for the last day (model_base_price) ────────
    #    Feed the window ending at the second-to-last row into the model
    #    so we get what the model thinks "today's" close is.
    base_window = scaled_data[-SEQ_LEN - 1:-1].copy()   # shape (SEQ_LEN, F)
    with torch.no_grad():
        x_base = torch.tensor(base_window, dtype=torch.float32).unsqueeze(0).to(device)
        pred_base_scaled = model(x_base).cpu().numpy().flatten()[0]

    dummy_base = np.zeros((1, num_features), dtype=np.float32)
    dummy_base[0, 0] = pred_base_scaled
    model_base_price = float(scaler.inverse_transform(dummy_base)[0, 0])

    # ── Predict future days ───────────────────────────────────────────────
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


    # ── Compute daily returns using model's own baseline ─────────────────
    #    day 1 chg% = raw[0] / model_base_price - 1
    #      (change from model's "last day" prediction to model's "day 1")
    #    day N chg% = raw[N] / raw[N-1] - 1
    #      (inter-day change within model's forecast)
    #
    #    Example: last day close=$130, model_base=$100, raw[0]=$101
    #      → day 1 chg = 101/100 - 1 = +1%
    #      → adjusted day 1 = 130 * 1.01 = $131.30
    daily_returns = np.zeros(len(raw_future))
    if model_base_price != 0:
        daily_returns[0] = (float(raw_future[0]) / model_base_price) - 1.0
    for i in range(1, len(raw_future)):
        prev_p = float(raw_future[i - 1])
        if prev_p != 0:
            daily_returns[i] = (float(raw_future[i]) / prev_p) - 1.0

    # ── Replay returns starting from the REAL last closing price ──────────
    if actual_last_close is None:
        actual_last_close = model_base_price

    future_prices = np.zeros(len(raw_future), dtype=np.float64)
    price = actual_last_close
    for i, r in enumerate(daily_returns):
        price = price * (1.0 + r)
        future_prices[i] = price

    mt = (model_type or "unknown").upper()
    print(f"[{mt}] Last close: ${actual_last_close:.2f}  |  "
          f"Model base: ${model_base_price:.2f}  |  "
          f"Day1 chg: {daily_returns[0]:+.2%}  ->  "
          f"Adjusted day1: ${future_prices[0]:.2f}")

    # Generate future business dates (trading days)
    future_dates = pd.bdate_range(start=last_date + pd.Timedelta(days=1),
                                  periods=future_days)

    return future_dates, future_prices, raw_future, np.array(daily_returns), model_base_price

