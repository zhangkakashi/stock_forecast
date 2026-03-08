"""
Hybrid XGBoost + LSTM Model.

Architecture:
  1. XGBoost (feature selection & residual layer):
     - Trained on flattened tabular features to predict Close price.
     - Identifies top-K most important features via feature_importances_.
     - Generates residuals (actual - XGB prediction) as an extra signal.

  2. LSTM (time-series prediction layer):
     - Receives only the top-K selected features + XGBoost residual channel.
     - Captures temporal patterns in the reduced feature space.
     - Produces the final Close price prediction.

The XGBoost is trained ONCE before the LSTM training loop begins.
During LSTM training, XGBoost is frozen (no gradient flow).
"""
import io
import pickle
import numpy as np
import torch
import torch.nn as nn
import xgboost as xgb


class HybridXGBLSTMModel(nn.Module):
    """
    Hybrid model: XGBoost for feature selection + residual correction,
    LSTM for time-series regression on the selected features.
    """

    def __init__(self, input_size: int, hidden_size: int, num_layers: int,
                 dropout: float = 0.2, top_k: int = 8):
        """
        Parameters
        ----------
        input_size  : total number of input features (all features)
        hidden_size : LSTM hidden dimension
        num_layers  : number of LSTM layers
        dropout     : dropout rate
        top_k       : number of top features to keep from XGBoost importance
        """
        super().__init__()
        self.input_size = input_size
        self.top_k = min(top_k, input_size)
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout_rate = dropout

        # XGBoost model (trained separately, not part of PyTorch graph)
        self.xgb_model = xgb.XGBRegressor(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=42,
            n_jobs=-1,
        )

        # Feature mask: which columns to keep (set after fit_xgb)
        # Default: keep first top_k columns
        self.register_buffer(
            "feature_mask",
            torch.ones(input_size, dtype=torch.bool)
        )
        self._xgb_fitted = False

        # LSTM operates on: top_k selected features + 1 residual channel
        lstm_input_size = self.top_k + 1
        self.lstm = nn.LSTM(
            input_size=lstm_input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, 1)

    def fit_xgb(self, X_flat: np.ndarray, y_flat: np.ndarray):
        """
        Train XGBoost on flattened (non-sequential) data and determine
        the top-K important features.

        Parameters
        ----------
        X_flat : (N, num_features) — last timestep of each training window
        y_flat : (N,) — target Close values
        """
        print(f"[HYBRID] Training XGBoost on {X_flat.shape[0]} samples, "
              f"{X_flat.shape[1]} features ...")

        self.xgb_model.fit(X_flat, y_flat)

        # Get feature importances and select top-K
        importances = self.xgb_model.feature_importances_
        top_indices = np.argsort(importances)[-self.top_k:]
        top_indices = np.sort(top_indices)  # keep original order

        # Ensure column 0 (Close) is always included
        if 0 not in top_indices:
            top_indices = np.concatenate([[0], top_indices[:self.top_k - 1]])
            top_indices = np.sort(top_indices)

        # Build boolean mask
        mask = torch.zeros(self.input_size, dtype=torch.bool)
        mask[top_indices] = True
        self.feature_mask = mask.to(self.feature_mask.device)
        self._xgb_fitted = True

        # Print feature importance ranking
        sorted_idx = np.argsort(importances)[::-1]
        print(f"[HYBRID] XGBoost feature importance (top {self.top_k}):")
        for rank, idx in enumerate(sorted_idx[:self.top_k]):
            selected = "*" if idx in top_indices else " "
            print(f"  {selected} #{rank+1:2d}  feature[{idx:2d}]  "
                  f"importance={importances[idx]:.4f}")

        # Evaluate XGBoost standalone performance
        xgb_pred = self.xgb_model.predict(X_flat)
        xgb_mse = np.mean((y_flat - xgb_pred) ** 2)
        print(f"[HYBRID] XGBoost train MSE: {xgb_mse:.6f}")
        print(f"[HYBRID] Selected {self.top_k} features -> "
              f"LSTM input size: {self.top_k + 1} (features + residual)")

    def _compute_xgb_residuals(self, x: torch.Tensor) -> torch.Tensor:
        """
        Run XGBoost prediction on the last timestep of each sequence,
        then broadcast the residual across all timesteps.

        Parameters
        ----------
        x : (batch, seq_len, num_features) — full feature tensor

        Returns
        -------
        residuals : (batch, seq_len, 1) — XGBoost residual channel
        """
        batch_size, seq_len, _ = x.shape
        device = x.device

        if not self._xgb_fitted:
            # Before XGBoost is trained, return zeros
            return torch.zeros(batch_size, seq_len, 1, device=device)

        # Use last timestep features for XGBoost prediction
        x_last = x[:, -1, :].detach().cpu().numpy()  # (batch, features)
        xgb_pred = self.xgb_model.predict(x_last)     # (batch,)

        # Target is column 0 (Close) of the last timestep
        actual_last = x[:, -1, 0].detach().cpu().numpy()  # (batch,)
        residual = actual_last - xgb_pred                  # (batch,)

        # Broadcast residual to all timesteps
        residual_tensor = torch.tensor(
            residual, dtype=torch.float32, device=device
        ).unsqueeze(1).unsqueeze(2).expand(-1, seq_len, 1)

        return residual_tensor

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : (batch, seq_len, input_size) — full feature tensor

        Returns
        -------
        out : (batch, 1) — predicted Close price (scaled)
        """
        # 1. Compute XGBoost residuals
        residuals = self._compute_xgb_residuals(x)   # (batch, seq_len, 1)

        # 2. Select top-K features
        mask = self.feature_mask.to(x.device)
        x_selected = x[:, :, mask]                     # (batch, seq_len, top_k)

        # 3. Concatenate selected features + residual channel
        x_combined = torch.cat([x_selected, residuals], dim=2)  # (batch, seq_len, top_k+1)

        # 4. LSTM forward
        out, _ = self.lstm(x_combined)
        out = self.dropout(out[:, -1, :])
        return self.fc(out)

    # ── Checkpoint save/load (handles both XGBoost + LSTM) ────────────────

    def save_checkpoint(self, path: str):
        """Save both XGBoost and LSTM state to a single file."""
        # Serialize XGBoost model to bytes
        xgb_buffer = io.BytesIO()
        pickle.dump(self.xgb_model, xgb_buffer)
        xgb_bytes = xgb_buffer.getvalue()

        checkpoint = {
            "lstm_state_dict": self.state_dict(),
            "xgb_model_bytes": xgb_bytes,
            "xgb_fitted": self._xgb_fitted,
            "feature_mask": self.feature_mask.cpu(),
            "top_k": self.top_k,
            "input_size": self.input_size,
        }
        torch.save(checkpoint, path)

    def load_checkpoint(self, path: str, device=None):
        """Load both XGBoost and LSTM state from a checkpoint file."""
        checkpoint = torch.load(path, map_location=device or "cpu")

        # Restore XGBoost
        xgb_buffer = io.BytesIO(checkpoint["xgb_model_bytes"])
        self.xgb_model = pickle.load(xgb_buffer)
        self._xgb_fitted = checkpoint["xgb_fitted"]

        # Restore feature mask
        self.feature_mask = checkpoint["feature_mask"].to(
            device or "cpu"
        )

        # Restore LSTM state dict
        self.load_state_dict(checkpoint["lstm_state_dict"])

