"""
Time-series regression models: LSTM, GRU, Transformer, Hybrid (XGBoost+LSTM).
Use build_model() to instantiate the chosen architecture.
"""
import math
import torch
import torch.nn as nn

from src.hybrid_model import HybridXGBLSTMModel


# ═══════════════════════════════════════════════════════════════════════════════
#  LSTM
# ═══════════════════════════════════════════════════════════════════════════════
class LSTMModel(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, num_layers: int,
                 dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size  = input_size,
            hidden_size = hidden_size,
            num_layers  = num_layers,
            batch_first = True,
            dropout     = dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc      = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        out    = self.dropout(out[:, -1, :])
        return self.fc(out)


# ═══════════════════════════════════════════════════════════════════════════════
#  GRU
# ═══════════════════════════════════════════════════════════════════════════════
class GRUModel(nn.Module):
    """
    GRU (Gated Recurrent Unit) — Fewer parameters than LSTM, faster to train,
    and often achieves comparable performance on time-series tasks.
    """
    def __init__(self, input_size: int, hidden_size: int, num_layers: int,
                 dropout: float = 0.2):
        super().__init__()
        self.gru = nn.GRU(
            input_size  = input_size,
            hidden_size = hidden_size,
            num_layers  = num_layers,
            batch_first = True,
            dropout     = dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc      = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        out    = self.dropout(out[:, -1, :])
        return self.fc(out)


# ═══════════════════════════════════════════════════════════════════════════════
#  Transformer
# ═══════════════════════════════════════════════════════════════════════════════
class PositionalEncoding(nn.Module):
    """Standard sinusoidal positional encoding."""
    def __init__(self, d_model: int, max_len: int = 500, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float()
                             * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)                          # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


class TransformerModel(nn.Module):
    """
    Transformer Encoder for time-series regression.
    Uses Multi-Head Self-Attention to capture dependencies between any two
    time steps in the sequence. Unlike RNNs, which propagate information
    sequentially, Transformers are theoretically better at capturing
    long-range dependencies.

    Architecture: Input Projection -> Positional Encoding -> N x TransformerEncoderLayer -> FC
    """
    def __init__(self, input_size: int, hidden_size: int, num_layers: int,
                 dropout: float = 0.2, nhead: int = 4):
        super().__init__()
        self.d_model = hidden_size

        # Project input features to d_model dimension
        self.input_proj = nn.Linear(input_size, hidden_size)
        self.pos_enc    = PositionalEncoding(hidden_size, dropout=dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model         = hidden_size,
            nhead           = nhead,
            dim_feedforward = hidden_size * 4,
            dropout         = dropout,
            batch_first     = True,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers
        )
        self.dropout = nn.Dropout(dropout)
        self.fc      = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : (batch, seq_len, input_size)
        """
        x = self.input_proj(x)                # (batch, seq_len, d_model)
        x = self.pos_enc(x)
        x = self.transformer_encoder(x)       # (batch, seq_len, d_model)
        x = self.dropout(x[:, -1, :])         # take last time-step
        return self.fc(x)                      # (batch, 1)


# ═══════════════════════════════════════════════════════════════════════════════
#  Factory
# ═══════════════════════════════════════════════════════════════════════════════
_MODELS = {
    "lstm":        LSTMModel,
    "gru":         GRUModel,
    "transformer": TransformerModel,
    "hybrid":      HybridXGBLSTMModel,
}

_MODEL_DESCRIPTIONS = {
    "lstm":        "LSTM (Long Short-Term Memory)    — Classic RNN variant with forget gates for long-term memory",
    "gru":         "GRU  (Gated Recurrent Unit)      — Fewer params than LSTM, faster training, similar performance",
    "transformer": "Transformer (Self-Attention)      — Parallel computation, models dependencies between any time steps",
    "hybrid":      "Hybrid (XGBoost + LSTM)           — XGBoost feature selection + residual correction, LSTM time-series",
}

AVAILABLE_MODELS = list(_MODELS.keys())


def list_models():
    """Print all available model architectures with descriptions."""
    print("\n+======================================================================+")
    print("|                      Available Models                              |")
    print("+======================================================================+")
    for name in AVAILABLE_MODELS:
        desc = _MODEL_DESCRIPTIONS[name]
        print(f"|  {name:<14} | {desc:<51} |")
    print("+======================================================================+")
    print(f"\nUsage:  python main.py --model <name>")
    print(f"        python main.py --model all     (run all models)\n")


def build_model(model_type: str, input_size: int, hidden_size: int,
                num_layers: int, dropout: float) -> nn.Module:
    """
    Instantiate a model by name.

    Parameters
    ----------
    model_type : one of 'lstm', 'gru', 'transformer'
    """
    key = model_type.lower()
    if key not in _MODELS:
        raise ValueError(f"Unknown model '{model_type}'. "
                         f"Choose from: {AVAILABLE_MODELS}")
    print(f"[Model] Building {key.upper()} model")
    return _MODELS[key](
        input_size  = input_size,
        hidden_size = hidden_size,
        num_layers  = num_layers,
        dropout     = dropout,
    )

