"""
Training loop with early stopping and LR scheduling.
Includes smart caching: skips training if the checkpoint already exists
and was trained on the same data.
"""
import os
import hashlib
import json
import torch
import torch.nn as nn
import numpy as np
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau

from src import config as cfg
from src.config import LR, EPOCHS, PATIENCE, OUTPUT_DIR, MODEL_TYPE


def _is_hybrid(model) -> bool:
    """Check if the model is a HybridXGBLSTMModel."""
    return hasattr(model, "fit_xgb") and hasattr(model, "save_checkpoint")


def get_checkpoint_path(model_type: str = None, ticker: str = None) -> str:
    """Return checkpoint path for the given model type and ticker."""
    mt = (model_type or MODEL_TYPE).lower()
    tk = (ticker or cfg.TICKER).upper()
    return os.path.join(OUTPUT_DIR, f"{tk}_best_{mt}.pt")


def _meta_path(model_type: str = None, ticker: str = None) -> str:
    """Return the metadata file path that records training data hash."""
    mt = (model_type or MODEL_TYPE).lower()
    tk = (ticker or cfg.TICKER).upper()
    return os.path.join(OUTPUT_DIR, f"{tk}_best_{mt}.meta.json")


def _data_hash(scaled_data: np.ndarray) -> str:
    """Compute a fast hash of the training data to detect changes."""
    return hashlib.sha256(scaled_data.tobytes()).hexdigest()


def _is_up_to_date(model_type: str, scaled_data: np.ndarray,
                   ticker: str = None) -> bool:
    """Check if the existing checkpoint was trained on the same data."""
    ckpt = get_checkpoint_path(model_type, ticker)
    meta = _meta_path(model_type, ticker)
    if not os.path.exists(ckpt) or not os.path.exists(meta):
        return False
    try:
        with open(meta, "r") as f:
            info = json.load(f)
        return info.get("data_hash") == _data_hash(scaled_data)
    except Exception:
        return False


def _save_meta(model_type: str, scaled_data: np.ndarray,
               ticker: str = None):
    """Save metadata alongside the checkpoint."""
    meta = _meta_path(model_type, ticker)
    info = {"data_hash": _data_hash(scaled_data)}
    with open(meta, "w") as f:
        json.dump(info, f)


CHECKPOINT_PATH = get_checkpoint_path()


def train(model, train_loader, val_loader, device, model_type: str = None,
          scaled_data: np.ndarray = None, ticker: str = None):
    """
    Train the model. If *scaled_data* is provided and a checkpoint already
    exists that was trained on identical data, training is skipped entirely.
    If data has changed but an old checkpoint exists, load it and fine-tune
    with fewer epochs (incremental training).
    """
    mt = (model_type or "unknown").upper()
    checkpoint = get_checkpoint_path(model_type, ticker)

    # ── Skip training if data hasn't changed ──────────────────────────────
    if scaled_data is not None and _is_up_to_date(model_type, scaled_data, ticker):
        print(f"\n[{mt}] Checkpoint is up-to-date, skipping training.")
        if _is_hybrid(model):
            model.load_checkpoint(checkpoint, device)
        else:
            model.load_state_dict(torch.load(checkpoint, map_location=device))
        return None     # None signals "no new training happened"

    # ── Incremental training: load old weights if available ───────────────
    max_epochs = EPOCHS
    if os.path.exists(checkpoint):
        print(f"\n[{mt}] Data changed, loading old checkpoint for fine-tuning ...")
        try:
            if _is_hybrid(model):
                model.load_checkpoint(checkpoint, device)
            else:
                model.load_state_dict(torch.load(checkpoint, map_location=device))
            max_epochs = max(10, EPOCHS // 5)   # 20% of full epochs
            print(f"[{mt}] Fine-tune mode: {max_epochs} epochs "
                  f"(vs {EPOCHS} full)")
        except Exception as e:
            print(f"[{mt}] Could not load old checkpoint ({e}), "
                  f"training from scratch.")
            max_epochs = EPOCHS
    else:
        print(f"\n[{mt}] No existing checkpoint, training from scratch "
              f"({EPOCHS} epochs) ...")

    # ── Pre-train XGBoost for hybrid model ────────────────────────────────
    if _is_hybrid(model):
        X_flat_list, y_flat_list = [], []
        for X_batch, y_batch in train_loader:
            # Use last timestep of each window as tabular features
            X_flat_list.append(X_batch[:, -1, :].numpy())
            y_flat_list.append(y_batch.numpy().flatten())
        X_flat = np.concatenate(X_flat_list, axis=0)
        y_flat = np.concatenate(y_flat_list, axis=0)
        model.fit_xgb(X_flat, y_flat)

    model.to(device)

    criterion = nn.MSELoss()
    optimizer = Adam(model.parameters(), lr=LR)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5,
                                  patience=5)

    best_val_loss  = float("inf")
    epochs_no_improve = 0
    history = {"train_loss": [], "val_loss": []}

    for epoch in range(1, max_epochs + 1):
        # ── Training ──────────────────────────────────────────────────────────
        model.train()
        train_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            preds = model(X_batch)
            loss  = criterion(preds, y_batch)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item() * len(X_batch)
        train_loss /= len(train_loader.dataset)

        # ── Validation ────────────────────────────────────────────────────────
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                preds    = model(X_batch)
                val_loss += criterion(preds, y_batch).item() * len(X_batch)
        val_loss /= len(val_loader.dataset)

        scheduler.step(val_loss)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        print(f"[{mt}] Epoch [{epoch:3d}/{max_epochs}]  "
              f"Train Loss: {train_loss:.6f}  Val Loss: {val_loss:.6f}")

        # ── Early stopping & checkpointing ────────────────────────────────────
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_no_improve = 0
            if _is_hybrid(model):
                model.save_checkpoint(checkpoint)
            else:
                torch.save(model.state_dict(), checkpoint)
            print(f"  * Best model saved -> {checkpoint} (val_loss={best_val_loss:.6f})")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= PATIENCE:
                print(f"[{mt}] Early stopping triggered after {epoch} epochs.")
                break

    print(f"\n[{mt}] Training complete. Best val loss: {best_val_loss:.6f}")

    # Save metadata for cache check on next run
    if scaled_data is not None:
        _save_meta(model_type, scaled_data, ticker)

    return history

