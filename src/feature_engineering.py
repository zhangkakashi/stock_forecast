"""
Add technical indicators and scale features to [0, 1].
Returns the scaled numpy array, the feature column names, and the fitted scaler.
"""
import pickle
import os

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import ta

from src.config import TARGET_COL, OUTPUT_DIR


def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Add common technical indicators; drop rows with NaN."""
    df = df.copy()

    close = df["Close"]
    high  = df["High"]
    low   = df["Low"]
    vol   = df["Volume"]

    # ── Moving averages ───────────────────────────────────────────────────────
    df["SMA_20"]  = ta.trend.sma_indicator(close, window=20)
    df["SMA_50"]  = ta.trend.sma_indicator(close, window=50)
    df["EMA_12"]  = ta.trend.ema_indicator(close, window=12)

    # ── RSI ───────────────────────────────────────────────────────────────────
    df["RSI_14"]  = ta.momentum.rsi(close, window=14)

    # ── MACD ──────────────────────────────────────────────────────────────────
    macd          = ta.trend.MACD(close)
    df["MACD"]    = macd.macd()
    df["MACD_sig"]= macd.macd_signal()
    df["MACD_dif"]= macd.macd_diff()

    # ── Bollinger Bands ───────────────────────────────────────────────────────
    bb            = ta.volatility.BollingerBands(close, window=20)
    df["BB_upper"]= bb.bollinger_hband()
    df["BB_lower"]= bb.bollinger_lband()
    df["BB_mid"]  = bb.bollinger_mavg()

    # ── Average True Range ────────────────────────────────────────────────────
    df["ATR_14"]  = ta.volatility.average_true_range(high, low, close, window=14)

    # ── On-Balance Volume ─────────────────────────────────────────────────────
    df["OBV"]     = ta.volume.on_balance_volume(close, vol)

    df.dropna(inplace=True)
    return df


def scale_data(df: pd.DataFrame):
    """
    Scale all numeric columns with MinMaxScaler.
    Returns:
        scaled_array : np.ndarray  shape (N, F)
        feature_cols : list[str]
        scaler       : fitted MinMaxScaler
        target_idx   : int  – index of the target column in feature_cols
    """
    # Keep only numeric columns; ensure Close (target) is present
    feature_cols = [c for c in df.columns if df[c].dtype != object]
    # Move target to front for easy indexing
    feature_cols = [TARGET_COL] + [c for c in feature_cols if c != TARGET_COL]

    data = df[feature_cols].values.astype(np.float32)

    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled = scaler.fit_transform(data)

    # Persist scaler for later inverse-transform
    scaler_path = os.path.join(OUTPUT_DIR, "scaler.pkl")
    with open(scaler_path, "wb") as f:
        pickle.dump(scaler, f)

    return scaled, feature_cols, scaler, 0   # target_idx == 0


def load_scaler():
    scaler_path = os.path.join(OUTPUT_DIR, "scaler.pkl")
    with open(scaler_path, "rb") as f:
        return pickle.load(f)

