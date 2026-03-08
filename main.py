"""
main.py – Orchestrates the full stock-price prediction pipeline.

Usage:
    python main.py [--ticker SPY] [--model lstm] [--future_days 10]
    python main.py --model all          # train & predict with every model
    python main.py --list_models        # show available models and exit
"""
import argparse
import random
import numpy as np
import torch

import src.config as cfg
from src.data_fetcher       import load_data
from src.feature_engineering import add_technical_indicators, scale_data
from src.dataset            import make_dataloaders
from src.model              import build_model, AVAILABLE_MODELS, list_models
from src.train              import train
from src.evaluate           import evaluate
from src.visualize          import plot_combined_results
from src.predict            import predict_future


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args():
    parser = argparse.ArgumentParser(description="LSTM / GRU / Transformer Stock Price Predictor")
    parser.add_argument("--ticker", type=str, default=cfg.TICKER)
    parser.add_argument("--model",  type=str, default="all",
                        choices=AVAILABLE_MODELS + ["all"],
                        help=f"Model architecture: {AVAILABLE_MODELS + ['all']} (default: all)")
    parser.add_argument("--start",  type=str, default=cfg.START_DATE)
    parser.add_argument("--end",    type=str, default=cfg.END_DATE)
    parser.add_argument("--future_days", type=int, default=10,
                        help="Number of future trading days to predict (default: 10)")
    parser.add_argument("--list_models", action="store_true",
                        help="List all available models and exit")
    return parser.parse_args()


def run_single_model(model_type, scaled_data, num_features, train_loader,
                     val_loader, test_loader, device, args):
    """Train (or load cached), evaluate, and predict for one model type."""
    mt = model_type.upper()
    print(f"\n{'='*60}")
    print(f"  Running model: {mt}")
    print(f"{'='*60}\n")

    set_seed(cfg.SEED)

    # ── Build model ────────────────────────────────────────────────────────
    model = build_model(
        model_type  = model_type,
        input_size  = cfg.INPUT_SIZE,
        hidden_size = cfg.HIDDEN_SIZE,
        num_layers  = cfg.NUM_LAYERS,
        dropout     = cfg.DROPOUT,
    )
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[{mt}] Model parameters: {total_params:,}")

    # ── Train (skips automatically if data hasn't changed) ─────────────────
    history = train(model, train_loader, val_loader, device,
                    model_type=model_type, scaled_data=scaled_data,
                    ticker=cfg.TICKER)

    # ── Evaluate ───────────────────────────────────────────────────────────
    actual_prices, pred_prices = evaluate(model, test_loader, device,
                                          num_features, model_type=model_type,
                                          ticker=cfg.TICKER)

    # ── Predict future ─────────────────────────────────────────────────────
    future_dates, future_prices, raw_prices, daily_returns, model_base = \
        None, None, None, None, None
    if args.future_days > 0:
        future_dates, future_prices, raw_prices, daily_returns, model_base = predict_future(
            model            = model,
            scaled_data      = scaled_data,
            num_features     = num_features,
            future_days      = args.future_days,
            device           = device,
            last_date        = args._df.index[-1],
            actual_last_close= float(args._df["Close"].iloc[-1]),
            model_type       = model_type,
            ticker           = cfg.TICKER,
        )

    return future_dates, future_prices, raw_prices, daily_returns, model_base


def main():
    args = parse_args()

    # ── List models and exit ───────────────────────────────────────────────
    if args.list_models:
        list_models()
        return

    # Override config with CLI args
    cfg.TICKER     = args.ticker
    cfg.START_DATE = args.start
    cfg.END_DATE   = args.end

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Main] Device: {device}")

    # ── 1. Fetch data ──────────────────────────────────────────────────────
    df = load_data(cfg.TICKER, cfg.START_DATE, cfg.END_DATE)
    print(f"[Main] Raw data shape : {df.shape}")

    # ── 2. Feature engineering ─────────────────────────────────────────────
    df = add_technical_indicators(df)
    print(f"[Main] After indicators: {df.shape}")

    scaled_data, feature_cols, scaler, target_idx = scale_data(df)
    num_features   = scaled_data.shape[1]
    cfg.INPUT_SIZE = num_features
    print(f"[Main] Features ({num_features}): {feature_cols}")

    # ── 3. Build DataLoaders ───────────────────────────────────────────────
    train_loader, val_loader, test_loader, split_indices = make_dataloaders(scaled_data)
    print(f"[Main] Train batches: {len(train_loader)} | "
          f"Val batches: {len(val_loader)} | Test batches: {len(test_loader)}")

    # ── 4. Determine which models to run ───────────────────────────────────
    if args.model == "all":
        models_to_run = AVAILABLE_MODELS
    else:
        models_to_run = [args.model]

    # Stash df on args so run_single_model can access it
    args._df = df

    all_future_results = {}   # { model_name: (future_dates, adjusted, raw, returns, model_base) }

    for model_type in models_to_run:
        future_dates, future_prices, raw_prices, daily_returns, model_base = run_single_model(
            model_type   = model_type,
            scaled_data  = scaled_data,
            num_features = num_features,
            train_loader = train_loader,
            val_loader   = val_loader,
            test_loader  = test_loader,
            device       = device,
            args         = args,
        )
        if future_dates is not None:
            all_future_results[model_type] = (future_dates, future_prices,
                                              raw_prices, daily_returns,
                                              model_base)

    # ── 5. One combined chart for all selected models ─────────────────────
    if all_future_results:
        full_close = scaler.inverse_transform(scaled_data)[:, 0]
        plot_combined_results(
            dates       = df.index,
            actual_full = full_close,
            all_results = all_future_results,
        )


if __name__ == "__main__":
    main()

