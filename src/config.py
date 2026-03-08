"""
Global configuration – tweak these values to experiment.
"""
import os
from datetime import date

# ── Data ──────────────────────────────────────────────────────────────────────
TICKER     = "SPY"           # Stock ticker symbol
START_DATE = "2015-01-01"
END_DATE   = date.today().strftime("%Y-%m-%d")   # default: today

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR    = os.path.join(BASE_DIR, "data")
OUTPUT_DIR  = os.path.join(BASE_DIR, "outputs")

os.makedirs(DATA_DIR,   exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Feature engineering ───────────────────────────────────────────────────────
TARGET_COL  = "Close"        # Column we want to predict
SEQ_LEN     = 60             # Look-back window (trading days)

# ── Train / val / test split (fractions must sum to 1.0) ─────────────────────
TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
# TEST_RATIO  = 1 - TRAIN_RATIO - VAL_RATIO  (implicit)

# ── Model hyper-parameters ────────────────────────────────────────────────────
MODEL_TYPE  = "lstm"         # "lstm", "gru", or "transformer"
INPUT_SIZE  = None           # Set automatically after feature engineering
HIDDEN_SIZE = 128
NUM_LAYERS  = 2
DROPOUT     = 0.2

# ── Training ──────────────────────────────────────────────────────────────────
BATCH_SIZE  = 64
LR          = 1e-3
EPOCHS      = 100
PATIENCE    = 15             # Early-stopping patience

# ── Reproducibility ───────────────────────────────────────────────────────────
SEED        = 42

