"""
Evaluate the best model on the test set.
"""
import numpy as np
import torch
from sklearn.metrics import mean_squared_error, mean_absolute_error

from src.feature_engineering import load_scaler
from src.train import get_checkpoint_path


def evaluate(model, test_loader, device, num_features: int,
             model_type: str = None, ticker: str = None):
    """
    Load the best checkpoint, run inference, inverse-transform predictions,
    and print RMSE / MAE.

    Returns (actuals, predictions) as 1-D numpy arrays in original price scale.
    """
    checkpoint = get_checkpoint_path(model_type, ticker)
    if hasattr(model, "load_checkpoint"):
        model.load_checkpoint(checkpoint, device)
    else:
        model.load_state_dict(torch.load(checkpoint, map_location=device))
    model.to(device)
    model.eval()

    scaler = load_scaler()

    all_preds  = []
    all_actual = []

    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch = X_batch.to(device)
            preds   = model(X_batch).cpu().numpy()        # (batch, 1)
            actual  = y_batch.numpy()                     # (batch, 1)
            all_preds.append(preds)
            all_actual.append(actual)

    all_preds  = np.concatenate(all_preds,  axis=0).flatten()  # (N,)
    all_actual = np.concatenate(all_actual, axis=0).flatten()

    # Inverse-transform: build a dummy array of shape (N, num_features),
    # place scaled predictions in column 0 (Close), then inverse-transform.
    def inverse(vals):
        dummy = np.zeros((len(vals), num_features), dtype=np.float32)
        dummy[:, 0] = vals
        return scaler.inverse_transform(dummy)[:, 0]

    pred_prices   = inverse(all_preds)
    actual_prices = inverse(all_actual)

    rmse = np.sqrt(mean_squared_error(actual_prices, pred_prices))
    mae  = mean_absolute_error(actual_prices, pred_prices)
    mape = np.mean(np.abs((actual_prices - pred_prices) / actual_prices)) * 100

    mt = (model_type or "unknown").upper()
    print(f"\n-- {mt} Test-Set Evaluation --------------------------")
    print(f"  RMSE : {rmse:.4f}")
    print(f"  MAE  : {mae:.4f}")
    print(f"  MAPE : {mape:.2f}%")
    print(f"-------------------------------------------------\n")

    return actual_prices, pred_prices

