import os
import argparse
import random
from typing import Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, r2_score


# =========================================================
# Reproducibility
# =========================================================
def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


# =========================================================
# Models: sLSTM / mLSTM / xLSTM  (keep)
# Output is (B, T, 1)
# =========================================================
class sLSTM(nn.Module):
    """Simplified LSTM (single merged update gate)"""
    def __init__(self, input_size, head_size, num_heads, batch_first=True):
        super().__init__()
        self.hidden_size = head_size * num_heads
        self.batch_first = batch_first

        self.i2h = nn.Linear(input_size, 3 * self.hidden_size)
        self.h2h = nn.Linear(self.hidden_size, 3 * self.hidden_size)
        self.fc_out = nn.Linear(self.hidden_size, 1)

    def forward(self, x):
        if self.batch_first:
            x = x.transpose(0, 1)  # (T,B,C)

        _, B, _ = x.shape
        h = torch.zeros(B, self.hidden_size, device=x.device)
        c = torch.zeros(B, self.hidden_size, device=x.device)

        outs = []
        for xt in x:
            gates = self.i2h(xt) + self.h2h(h)
            update_gate, cellgate, outgate = gates.chunk(3, dim=1)

            update_gate = torch.sigmoid(update_gate)
            cellgate = torch.tanh(cellgate)
            outgate = torch.sigmoid(outgate)

            c = (1 - update_gate) * c + update_gate * cellgate
            h = outgate * torch.tanh(c)
            outs.append(h)

        outs = torch.stack(outs, dim=0)  # (T,B,H)
        if self.batch_first:
            outs = outs.transpose(0, 1)  # (B,T,H)
        return self.fc_out(outs)  # (B,T,1)


class mLSTM(nn.Module):
    """Matrix LSTM (matrix cell state per head)"""
    def __init__(self, input_size, head_size, num_heads, batch_first=True):
        super().__init__()
        self.input_size = input_size
        self.head_size = head_size
        self.num_heads = num_heads
        self.hidden_size = head_size * num_heads
        self.batch_first = batch_first

        self.W_i = nn.Linear(input_size, self.hidden_size)
        self.W_h = nn.Linear(self.hidden_size, self.hidden_size)
        self.W_o = nn.Linear(self.hidden_size + input_size, 1)

        self.W_key = nn.Linear(self.hidden_size, self.hidden_size)
        self.W_val = nn.Linear(self.hidden_size, self.hidden_size)

        self.U = nn.Parameter(torch.randn(self.num_heads, self.head_size, self.head_size))
        nn.init.xavier_uniform_(self.U)

        self.cell_to_hidden = nn.Linear(self.hidden_size, self.hidden_size)

    def forward(self, x):
        if self.batch_first:
            x = x.transpose(0, 1)  # (T,B,C)

        _, B, _ = x.shape
        h = torch.zeros(B, self.hidden_size, device=x.device)
        c = torch.zeros(B, self.num_heads, self.head_size, self.head_size, device=x.device)

        outs = []
        for xt in x:
            i = torch.sigmoid(self.W_i(xt) + self.W_h(h))

            key = self.W_key(h).view(B, self.num_heads, self.head_size)
            val = self.W_val(h).view(B, self.num_heads, self.head_size)
            new_c = torch.einsum("bhd,hde,bhe->bhde", key, self.U, val)

            i_reshaped = i.view(B, self.num_heads, self.head_size).mean(-1, keepdim=True).unsqueeze(-1)
            c = (1 - i_reshaped) * c + i_reshaped * new_c

            c_flat = c.mean(-1).reshape(B, self.hidden_size)
            h = torch.tanh(self.cell_to_hidden(c_flat))

            out_t = self.W_o(torch.cat([h, xt], dim=-1))  # (B,1)
            outs.append(out_t)

        outs = torch.stack(outs, dim=0)  # (T,B,1)
        if self.batch_first:
            outs = outs.transpose(0, 1)  # (B,T,1)
        return outs


class xLSTMCell(nn.Module):
    """Core cell for xLSTM"""
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.i2h = nn.Linear(input_size, 4 * hidden_size)
        self.h2h = nn.Linear(hidden_size, 4 * hidden_size)

    def forward(self, x, hidden):
        h, c = hidden
        gates = self.i2h(x) + self.h2h(h)
        ingate, forgetgate, cellgate, outgate = gates.chunk(4, dim=1)

        ingate = torch.sigmoid(ingate)
        forgetgate = torch.sigmoid(forgetgate)
        cellgate = torch.tanh(cellgate)
        outgate = torch.sigmoid(outgate)

        c = forgetgate * c + ingate * cellgate
        h = outgate * torch.tanh(c)
        return h, (h, c)


class xLSTM(nn.Module):
    """xLSTM implementation"""
    def __init__(self, input_size, head_size, num_heads, batch_first=True, layers="msm"):
        super().__init__()
        self.hidden_size = head_size * num_heads
        self.batch_first = batch_first
        self.cell = xLSTMCell(input_size, self.hidden_size)
        self.fc_out = nn.Linear(self.hidden_size, 1)

    def forward(self, x):
        if self.batch_first:
            x = x.transpose(0, 1)  # (T,B,C)

        _, B, _ = x.shape
        h = torch.zeros(B, self.hidden_size, device=x.device)
        c = torch.zeros(B, self.hidden_size, device=x.device)
        hidden = (h, c)

        outs = []
        for xt in x:
            h, hidden = self.cell(xt, hidden)
            outs.append(h)

        outs = torch.stack(outs, dim=0)  # (T,B,H)
        if self.batch_first:
            outs = outs.transpose(0, 1)  # (B,T,H)
        return self.fc_out(outs)  # (B,T,1)


# =========================================================
# Metrics
# =========================================================
def mape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-8) -> float:
    y_true = y_true.reshape(-1)
    y_pred = y_pred.reshape(-1)
    denom = np.where(np.abs(y_true) < eps, eps, np.abs(y_true))
    return float(np.mean(np.abs((y_pred - y_true) / denom)) * 100.0)


def directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    DA = mean( sign(y_t - y_{t-1}) == sign(yhat_t - y_{t-1}) )
    """
    y_true = y_true.reshape(-1)
    y_pred = y_pred.reshape(-1)
    if len(y_true) < 2 or len(y_pred) < 2:
        return float("nan")
    true_diff = y_true[1:] - y_true[:-1]
    pred_diff = y_pred[1:] - y_true[:-1]
    return float(np.mean(np.sign(true_diff) == np.sign(pred_diff)))


# =========================================================
# Train / Predict utilities
# =========================================================
def get_model_output_last_step(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    out = model(x)
    if isinstance(out, (tuple, list)):
        out = out[0]
    if out.dim() == 3:
        out = out[:, -1, :]  # (B,1)
    if out.dim() != 2:
        raise RuntimeError(f"Unexpected output shape: {out.shape}")
    return out


def train_model(model: nn.Module, train_loader: DataLoader, device: torch.device,
                epochs: int, lr: float, weight_decay: float) -> None:
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    model.train()
    for _ in tqdm(range(epochs), desc="Training", leave=False):
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            pred = get_model_output_last_step(model, xb)
            loss = criterion(pred, yb)
            if torch.isnan(loss) or torch.isinf(loss):
                return
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    preds = []
    for xb, _ in loader:
        xb = xb.to(device)
        pred = get_model_output_last_step(model, xb)
        preds.append(pred.cpu().numpy())
    return np.concatenate(preds, axis=0).reshape(-1, 1)


# =========================================================
# Model factory
# =========================================================
def make_model(model_name: str, input_size: int, head_size: int, num_heads: int) -> nn.Module:
    if model_name == "LSTM":
        # If proj_size unsupported, replace with: nn.LSTM(input_size, head_size, batch_first=True)
        return nn.LSTM(input_size, head_size, batch_first=True, proj_size=1)
    if model_name == "sLSTM":
        return sLSTM(input_size, head_size, num_heads, batch_first=True)
    if model_name == "mLSTM":
        return mLSTM(input_size, head_size, num_heads, batch_first=True)
    if model_name == "xLSTM":
        return xLSTM(input_size, head_size, num_heads, batch_first=True, layers="msm")
    raise ValueError(f"Unknown model_name: {model_name}")


# =========================================================
# Dataset builder (multivariate X, single target y)
# =========================================================
def create_dataset_multivar(X_2d: np.ndarray, y_1d: np.ndarray, seq_len: int) -> Tuple[torch.Tensor, torch.Tensor]:
    X_list, Y_list = [], []
    N = len(y_1d)
    for i in range(N - seq_len):
        X_list.append(X_2d[i:i + seq_len, :])
        Y_list.append(y_1d[i + seq_len])
    X_arr = np.stack(X_list, axis=0)  # (N-seq, seq, p)
    Y_arr = np.array(Y_list).reshape(-1, 1)
    return torch.tensor(X_arr, dtype=torch.float32), torch.tensor(Y_arr, dtype=torch.float32)


# =========================================================
# Core experiment per model: seq_len = 5/10/15
# Plot includes: Train Actual + Test Actual + Test Pred(seq=5/10/15)
# =========================================================
def run_one_model_seq_compare_multivar(
    model_name: str,
    dates_all: pd.Series,
    X_all_raw: np.ndarray,
    y_all_raw: np.ndarray,
    train_ratio: float,
    seq_lens: Tuple[int, int, int],
    batch_size: int,
    epochs: int,
    lr: float,
    weight_decay: float,
    head_size: int,
    num_heads: int,
    out_dir: str
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    N = len(y_all_raw)
    train_size = int(N * train_ratio)

    # split by time
    dates_tr = dates_all.iloc[:train_size].reset_index(drop=True)
    dates_te = dates_all.iloc[train_size:].reset_index(drop=True)

    X_tr_raw = X_all_raw[:train_size, :]
    X_te_raw = X_all_raw[train_size:, :]

    y_tr_raw = y_all_raw[:train_size]
    y_te_raw = y_all_raw[train_size:]

    # drop constant features based on TRAIN only
    col_range = X_tr_raw.max(axis=0) - X_tr_raw.min(axis=0)
    keep = col_range != 0
    X_tr_raw = X_tr_raw[:, keep]
    X_te_raw = X_te_raw[:, keep]

    # scale X and y separately (fit on train only)
    x_scaler = MinMaxScaler()
    y_scaler = MinMaxScaler()

    X_tr = x_scaler.fit_transform(X_tr_raw)
    X_te = x_scaler.transform(X_te_raw)

    y_tr = y_scaler.fit_transform(y_tr_raw.reshape(-1, 1)).reshape(-1)
    y_te = y_scaler.transform(y_te_raw.reshape(-1, 1)).reshape(-1)

    input_size = X_tr.shape[1]

    test_pred_lines = {}  # seq_len -> (dates_te[seq_len:], test_pred_rawscale)
    metrics_rows = []

    for seq_len in seq_lens:
        trainX, trainY = create_dataset_multivar(X_tr, y_tr, seq_len)
        testX, testY = create_dataset_multivar(X_te, y_te, seq_len)

        if len(trainX) == 0 or len(testX) == 0:
            continue

        train_loader = DataLoader(TensorDataset(trainX, trainY), batch_size=batch_size, shuffle=True)
        test_loader = DataLoader(TensorDataset(testX, testY), batch_size=batch_size, shuffle=False)

        model = make_model(model_name, input_size=input_size, head_size=head_size, num_heads=num_heads).to(device)
        train_model(model, train_loader, device, epochs=epochs, lr=lr, weight_decay=weight_decay)

        # predict on TEST (scaled y)
        test_pred_s = predict(model, test_loader, device)  # (Nte-seq,1) scaled
        test_pred = y_scaler.inverse_transform(test_pred_s).reshape(-1)

        # aligned test true y (raw scale)
        test_true = y_scaler.inverse_transform(testY.numpy()).reshape(-1)

        # metrics on TEST
        metrics_rows.append({
            "seq_len": seq_len,
            "test_MAE": float(mean_absolute_error(test_true, test_pred)),
            "test_MAPE(%)": mape(test_true, test_pred),
            "test_R2": float(r2_score(test_true, test_pred)),
            "test_DA": directional_accuracy(test_true, test_pred),
        })

        # store TEST pred line for plotting (THIS is what you want)
        test_pred_lines[seq_len] = {
            "dates": dates_te.iloc[seq_len:].reset_index(drop=True),
            "pred": test_pred
        }

    metrics_df = pd.DataFrame(metrics_rows).sort_values("seq_len").reset_index(drop=True)
    print(f"\n[{model_name}] TEST METRICS (MAE / MAPE / R^2 / DA)")
    with pd.option_context("display.max_columns", None, "display.width", 160):
        print(metrics_df)

    # plot: Train Actual + Test Actual + Test Pred(seq=5/10/15)
    plt.figure(figsize=(14, 5))

    # Train Actual
    plt.plot(dates_tr, y_tr_raw, label="Train Actual", linewidth=2)

    # Test Pred lines
    for seq_len in seq_lens:
        if seq_len in test_pred_lines:
            plt.plot(
                test_pred_lines[seq_len]["dates"],
                test_pred_lines[seq_len]["pred"],
                label=f"Test Pred (seq={seq_len})",
                linewidth=1.6,
                linestyle="--"
            )

    # Test Actual
    plt.plot(dates_te, y_te_raw, label="Test Actual", linewidth=2)

    # boundary
    if len(dates_te) > 0:
        plt.axvline(dates_te.iloc[0], linestyle="--")

    plt.title(f"{model_name} : Test Predictions for Different Sequence Lengths")
    plt.xlabel("Date")
    plt.ylabel("Target (Price)")
    plt.legend()
    plt.grid(True)

    fig_path = os.path.join(out_dir, f"{model_name}_test_pred_seq_4_12_20.png")
    plt.savefig(fig_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"[Saved] {fig_path}")


# =========================================================
# Args / Main
# =========================================================
def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--data_path", type=str, default="dateset/dataset+remote sensing.csv")
    parser.add_argument("--encoding", type=str, default="utf-8")
    parser.add_argument("--start_date", type=str, default="2019-01-01")
    parser.add_argument("--date_col", type=int, default=0, help="date column index (0-based)")
    parser.add_argument("--target_col", type=str, default="corn price", help="target column name to predict (y)")
    parser.add_argument("--out_dir", type=str, default="runs/multivar_test_pred_style")

    parser.add_argument("--train_ratio", type=float, default=0.8)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight_decay", type=float, default=1e-6)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--head_size", type=int, default=16)
    parser.add_argument("--num_heads", type=int, default=2)

    parser.add_argument("--font_size", type=int, default=14)

    # If your date column is like 20190104, use yyyymmdd; otherwise set auto
    parser.add_argument("--date_format", type=str, default="yyyymmdd", choices=["yyyymmdd", "auto"])

    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    ensure_dir(args.out_dir)
    plt.rcParams.update({"font.size": args.font_size})

    df = pd.read_csv(args.data_path, encoding=args.encoding)

    date_col_name = df.columns[args.date_col]
    if args.date_format == "yyyymmdd":
        df[date_col_name] = pd.to_datetime(df[date_col_name].astype(str), format="%Y%m%d", errors="coerce")
    else:
        df[date_col_name] = pd.to_datetime(df[date_col_name], errors="coerce")

    df = df.dropna(subset=[date_col_name]).sort_values(by=date_col_name).reset_index(drop=True)
    df = df[df[date_col_name] >= pd.to_datetime(args.start_date)].reset_index(drop=True)

    if args.target_col not in df.columns:
        raise ValueError(f"target_col='{args.target_col}' not found.")

    # features = all columns except date and target
    feature_cols = [c for c in df.columns if c != date_col_name and c != args.target_col]
    if len(feature_cols) == 0:
        raise ValueError("No feature columns found (excluding date & target).")

    # force numeric and drop non-numeric rows
    tmp = df[feature_cols + [args.target_col]].apply(pd.to_numeric, errors="coerce")
    keep_rows = tmp.notna().all(axis=1)
    df = df.loc[keep_rows].reset_index(drop=True)

    dates = df[date_col_name].reset_index(drop=True)
    y = df[args.target_col].astype(float).values
    X = df[feature_cols].astype(float).values

    seq_lens = (4, 12, 20)

    for model_name in ["LSTM", "sLSTM", "mLSTM", "xLSTM"]:
        run_one_model_seq_compare_multivar(
            model_name=model_name,
            dates_all=dates,
            X_all_raw=X,
            y_all_raw=y,
            train_ratio=args.train_ratio,
            seq_lens=seq_lens,
            batch_size=args.batch_size,
            epochs=args.epochs,
            lr=args.lr,
            weight_decay=args.weight_decay,
            head_size=args.head_size,
            num_heads=args.num_heads,
            out_dir=args.out_dir
        )


if __name__ == "__main__":

    main()
