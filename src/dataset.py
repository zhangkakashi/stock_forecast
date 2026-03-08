"""
PyTorch Dataset and DataLoader helpers.
Each sample is (X, y) where:
    X : Tensor shape (SEQ_LEN, num_features)   – look-back window
    y : Tensor shape (1,)                       – next day's scaled Close price
"""
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from src.config import SEQ_LEN, TRAIN_RATIO, VAL_RATIO, BATCH_SIZE, SEED


class StockDataset(Dataset):
    def __init__(self, data: np.ndarray, seq_len: int = SEQ_LEN):
        """
        data       : scaled array, shape (N, F); column 0 is the target.
        seq_len    : number of time steps in each input window.
        """
        self.seq_len = seq_len
        self.X, self.y = [], []

        for i in range(len(data) - seq_len):
            self.X.append(data[i : i + seq_len])          # (seq_len, F)
            self.y.append(data[i + seq_len, 0])            # next Close (col 0)

        self.X = torch.tensor(np.array(self.X), dtype=torch.float32)
        self.y = torch.tensor(np.array(self.y), dtype=torch.float32).unsqueeze(1)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def make_dataloaders(scaled_data: np.ndarray):
    """
    Split scaled_data into train / val / test DataLoaders.
    Returns (train_loader, val_loader, test_loader, split_indices).
    """
    n = len(scaled_data)
    n_train = int(n * TRAIN_RATIO)
    n_val   = int(n * VAL_RATIO)

    train_raw = scaled_data[:n_train]
    val_raw   = scaled_data[n_train : n_train + n_val]
    test_raw  = scaled_data[n_train + n_val :]

    # For val / test we include the last SEQ_LEN rows of the previous split
    # so that every sample has a full context window.
    val_raw  = scaled_data[n_train - SEQ_LEN : n_train + n_val]
    test_raw = scaled_data[n_train + n_val - SEQ_LEN :]

    g = torch.Generator().manual_seed(SEED)

    train_ds = StockDataset(train_raw)
    val_ds   = StockDataset(val_raw)
    test_ds  = StockDataset(test_raw)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  generator=g)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False)

    split_indices = (n_train, n_train + n_val)
    return train_loader, val_loader, test_loader, split_indices

