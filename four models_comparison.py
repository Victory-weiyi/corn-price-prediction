import os
import argparse
import random
from typing import Dict, Tuple, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MinMaxScaler


# -------------------------
# Seed
# -------------------------
def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# -------------------------
# Models: LSTM / sLSTM / mLSTM / xLSTM
# -------------------------

class VanillaLSTM(nn.Module):
    """Standard LSTM + Linear head, outputs per-timestep predictions"""
    def __init__(self, input_size: int, hidden_size: int, target_dim: int = 1, num_layers: int = 1, dropout: float = 0.0):
        super().__init__()
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size,
                            num_layers=num_layers, dropout=dropout if num_layers > 1 else 0.0,
                            batch_first=True)
        self.fc_out = nn.Linear(hidden_size, target_dim)

    def forward(self, x):
        out, _ = self.lstm(x)          # (B, T, H)
        out = self.fc_out(out)         # (B, T, target_dim)
        return out


class sLSTM(nn.Module):
    """sLSTM (simplified LSTM) - multivariate input, scalar target"""
    def __init__(self, input_size: int, head_size: int, num_heads: int, target_dim: int = 1, batch_first: bool = True):
        super().__init__()
        self.hidden_size = head_size * num_heads
        self.batch_first = batch_first

        self.i2h = nn.Linear(input_size, 3 * self.hidden_size)
        self.h2h = nn.Linear(self.hidden_size, 3 * self.hidden_size)
        self.fc_out = nn.Linear(self.hidden_size, target_dim)

    def forward(self, x):
        if self.batch_first:
            x = x.transpose(0, 1)  # (T, B, C)

        T, B, _ = x.shape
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

        outs = torch.stack(outs, dim=0)  # (T, B, H)
        if self.batch_first:
            outs = outs.transpose(0, 1)  # (B, T, H)

        return self.fc_out(outs)         # (B, T, target_dim)


class mLSTM(nn.Module):
    """mLSTM (matrix LSTM) - multivariate input, scalar target"""
    def __init__(self, input_size: int, head_size: int, num_heads: int, target_dim: int = 1, batch_first: bool = True):
        super().__init__()
        self.input_size = input_size
        self.head_size = head_size
        self.num_heads = num_heads
        self.hidden_size = head_size * num_heads
        self.batch_first = batch_first

        self.W_i = nn.Linear(input_size, self.hidden_size)
        self.W_h = nn.Linear(self.hidden_size, self.hidden_size)
        self.W_o = nn.Linear(self.hidden_size + input_size, target_dim)

        self.W_key = nn.Linear(self.hidden_size, self.hidden_size)
        self.W_val = nn.Linear(self.hidden_size, self.hidden_size)

        self.U = nn.Parameter(torch.randn(self.num_heads, self.head_size, self.head_size))
        nn.init.xavier_uniform_(self.U)

        self.cell_to_hidden = nn.Linear(self.hidden_size, self.hidden_size)

    def forward(self, x):
        if self.batch_first:
            x = x.transpose(0, 1)  # (T, B, C)

        T, B, _ = x.shape
        h = torch.zeros(B, self.hidden_size, device=x.device)
        c = torch.zeros(B, self.num_heads, self.head_size, self.head_size, device=x.device)

        outs = []
        for xt in x:
            i = torch.sigmoid(self.W_i(xt) + self.W_h(h))  # (B, hidden)

            key = self.W_key(h).view(B, self.num_heads, self.head_size)
            val = self.W_val(h).view(B, self.num_heads, self.head_size)

            new_c = torch.einsum("bhd,hde,bhe->bhde", key, self.U, val)

            i_reshaped = i.view(B, self.num_heads, self.head_size).mean(-1, keepdim=True).unsqueeze(-1)  # (B, H, 1, 1)
            c = (1 - i_reshaped) * c + i_reshaped * new_c

            c_flat = c.mean(-1).reshape(B, self.hidden_size)
            h = torch.tanh(self.cell_to_hidden(c_flat))

            out_t = self.W_o(torch.cat([h, xt], dim=-1))  # (B, target_dim)
            outs.append(out_t)

        outs = torch.stack(outs, dim=0)   # (T, B, target_dim)
        if self.batch_first:
            outs = outs.transpose(0, 1)   # (B, T, target_dim)
        return outs


class xLSTMCell(nn.Module):
    """Core cell for xLSTM"""
    def __init__(self, input_size: int, hidden_size: int):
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
    """xLSTM implementation - multivariate input, scalar target"""
    def __init__(self, input_size: int, head_size: int, num_heads: int, target_dim: int = 1, batch_first: bool = True):
        super().__init__()
        self.hidden_size = head_size * num_heads
        self.batch_first = batch_first
        self.cell = xLSTMCell(input_size, self.hidden_size)
        self.fc_out = nn.Linear(self.hidden_size, target_dim)

    def forward(self, x):
        if self.batch_first:
            x = x.transpose(0, 1)  # (T, B, C)

        T, B, _ = x.shape
        h = torch.zeros(B, self.hidden_size, device=x.device)
        c = torch.zeros(B, self.hidden_size, device=x.device)
        hidden = (h, c)

        outs = []
        for xt in x:
            h, hidden = self.cell(xt, hidden)
            outs.append(h)

        outs = torch.stack(outs, dim=0)  # (T, B, H)
        if self.batch_first:
            outs = outs.transpose(0, 1)  # (B, T, H)

        return self.fc_out(outs)         # (B, T, target_dim)


# -------------------------
# Utils: dataset & IO
# -------------------------
def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def parse_args():
    parser = argparse.ArgumentParser(description="Multivariate Time Series Forecasting with LSTM variants (PyCharm runnable)")

    parser.add_argument("--data_path", type=str, default="dateset/dataset_English.csv", help="CSV path (date + many features + target)")
    parser.add_argument("--encoding", type=str, default="utf-8", help="CSV encoding, e.g. gbk/utf-8")
    parser.add_argument("--date_col", type=int, default=0, help="date column index in CSV (default 0)")
    parser.add_argument("--target_col", type=str, default="corn price", help="target column name (y)")
    parser.add_argument("--start_date", type=str, default="2019-01-01", help="use data >= start_date")
    parser.add_argument("--out_dir", type=str, default="runs", help="output directory for plots")

    parser.add_argument("--seq_len", type=int, default=16, help="sequence length (time steps)")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--train_ratio", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--head_size", type=int, default=32)
    parser.add_argument("--num_heads", type=int, default=2)
    parser.add_argument("--lstm_hidden", type=int, default=128, help="hidden size for vanilla LSTM baseline")

    parser.add_argument("--fillna", type=str, default="ffill_bfill", choices=["drop", "ffill", "bfill", "ffill_bfill"],
                        help="how to handle missing values")

    parser.add_argument("--font_size", type=int, default=14)

    return parser.parse_args()


def create_dataset_multivariate(X: np.ndarray, y: np.ndarray, seq_len: int) -> Tuple[torch.Tensor, torch.Tensor]:
    dataX, dataY = [], []
    N = len(X)
    for i in range(N - seq_len):
        dataX.append(X[i:i + seq_len, :])
        dataY.append(y[i + seq_len, 0])
    X_seq = torch.tensor(np.array(dataX), dtype=torch.float32)
    y_next = torch.tensor(np.array(dataY).reshape(-1, 1), dtype=torch.float32)
    return X_seq, y_next


def get_model_output_last_step(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    out = model(x)

    if isinstance(out, (tuple, list)):
        out0 = None
        for item in out:
            if torch.is_tensor(item):
                out0 = item
                break
        if out0 is None:
            raise RuntimeError("Model returned tuple/list but no tensor found.")
        out = out0

    if out.dim() == 3:
        out = out[:, -1, :]
    elif out.dim() == 2:
        pass
    else:
        raise RuntimeError(f"Unexpected output shape: {out.shape}")

    if out.shape[-1] != 1:
        out = out[:, :1]
    return out


def train_model(model: nn.Module, model_name: str, train_loader: DataLoader, device: torch.device,
                epochs: int, lr: float, weight_decay: float) -> None:
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    for _ in tqdm(range(epochs), desc=f"Training {model_name}"):
        model.train()
        for inputs, targets in train_loader:
            inputs = inputs.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            preds = get_model_output_last_step(model, inputs)
            loss = criterion(preds, targets)
            loss.backward()
            optimizer.step()


@torch.no_grad()
def evaluate_model(model: nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    preds_list = []
    for inputs, _ in loader:
        inputs = inputs.to(device)
        preds = get_model_output_last_step(model, inputs)
        preds_list.append(preds.detach().cpu().numpy())
    if len(preds_list) == 0:
        return np.array([]).reshape(0, 1)
    return np.concatenate(preds_list, axis=0)


# -------------------------
# Metrics (NO MPE)
# -------------------------
def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = y_true.reshape(-1)
    y_pred = y_pred.reshape(-1)
    return float(np.mean(np.abs(y_true - y_pred)))


def mape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-8) -> float:
    y_true = y_true.reshape(-1)
    y_pred = y_pred.reshape(-1)
    denom = np.where(np.abs(y_true) < eps, eps, np.abs(y_true))
    return float(np.mean(np.abs((y_pred - y_true) / denom)) * 100.0)


def r2_score_np(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-12) -> float:
    y_true = y_true.reshape(-1)
    y_pred = y_pred.reshape(-1)
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return float(1.0 - ss_res / (ss_tot + eps))


def directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = y_true.reshape(-1)
    y_pred = y_pred.reshape(-1)
    if len(y_true) < 2:
        return float("nan")
    true_diff = y_true[1:] - y_true[:-1]
    pred_diff = y_pred[1:] - y_true[:-1]
    return float(np.mean(np.sign(true_diff) == np.sign(pred_diff)))


# -------------------------
# Main
# -------------------------
def main():
    args = parse_args()
    set_seed(args.seed)

    plt.rcParams.update({"font.size": args.font_size})
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ensure_dir(args.out_dir)

    if not os.path.exists(args.data_path):
        raise FileNotFoundError(f"CSV not found: {args.data_path}")

    data = pd.read_csv(args.data_path, encoding=args.encoding)
    if args.date_col < 0 or args.date_col >= data.shape[1]:
        raise ValueError(f"date_col={args.date_col} out of range for {data.shape[1]} columns")

    date_col_name = data.columns[args.date_col]
    if args.target_col not in data.columns:
        raise ValueError(f"target_col '{args.target_col}' not found.")

    data[date_col_name] = pd.to_datetime(data[date_col_name].astype(str), format="%Y%m%d", errors="coerce")
    data = data.dropna(subset=[date_col_name]).sort_values(by=date_col_name).reset_index(drop=True)

    data = data[data[date_col_name] >= pd.to_datetime(args.start_date)].reset_index(drop=True)
    if len(data) <= args.seq_len + 5:
        raise ValueError(f"Not enough data after start_date={args.start_date}, length={len(data)}")

    feature_cols = [c for c in data.columns if c not in [date_col_name, args.target_col]]
    if len(feature_cols) == 0:
        raise ValueError("No feature columns found (feature_cols empty). Check your CSV format.")

    for c in feature_cols + [args.target_col]:
        data[c] = pd.to_numeric(data[c], errors="coerce")

    if args.fillna == "drop":
        data = data.dropna(subset=feature_cols + [args.target_col]).reset_index(drop=True)
    elif args.fillna == "ffill":
        data[feature_cols + [args.target_col]] = data[feature_cols + [args.target_col]].ffill()
        data = data.dropna(subset=feature_cols + [args.target_col]).reset_index(drop=True)
    elif args.fillna == "bfill":
        data[feature_cols + [args.target_col]] = data[feature_cols + [args.target_col]].bfill()
        data = data.dropna(subset=feature_cols + [args.target_col]).reset_index(drop=True)
    else:
        data[feature_cols + [args.target_col]] = data[feature_cols + [args.target_col]].ffill().bfill()
        data = data.dropna(subset=feature_cols + [args.target_col]).reset_index(drop=True)

    if len(data) <= args.seq_len + 5:
        raise ValueError(f"Not enough data after NA handling, length={len(data)}")

    dates = data[date_col_name].copy()

    X = data[feature_cols].values.astype(np.float32)
    y = data[[args.target_col]].values.astype(np.float32)

    x_scaler = MinMaxScaler()
    y_scaler = MinMaxScaler()

    X_scaled = x_scaler.fit_transform(X)
    y_scaled = y_scaler.fit_transform(y)

    train_size = int(len(X_scaled) * args.train_ratio)
    X_train, X_test = X_scaled[:train_size], X_scaled[train_size:]
    y_train, y_test = y_scaled[:train_size], y_scaled[train_size:]
    train_dates = dates.iloc[:train_size].reset_index(drop=True)
    test_dates = dates.iloc[train_size:].reset_index(drop=True)

    trainX, trainY = create_dataset_multivariate(X_train, y_train, args.seq_len)
    testX, testY = create_dataset_multivariate(X_test, y_test, args.seq_len)

    trainY_dates = train_dates.iloc[args.seq_len:].reset_index(drop=True)
    testY_dates = test_dates.iloc[args.seq_len:].reset_index(drop=True)

    train_dataset = TensorDataset(trainX, trainY)
    test_dataset = TensorDataset(testX, testY)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    train_eval_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    input_size = X.shape[1]
    target_dim = 1

    models: Dict[str, nn.Module] = {
        "LSTM": VanillaLSTM(input_size=input_size, hidden_size=args.lstm_hidden, target_dim=target_dim),
        "sLSTM": sLSTM(input_size=input_size, head_size=args.head_size, num_heads=args.num_heads, target_dim=target_dim),
        "mLSTM": mLSTM(input_size=input_size, head_size=args.head_size, num_heads=args.num_heads, target_dim=target_dim),
        "xLSTM": xLSTM(input_size=input_size, head_size=args.head_size, num_heads=args.num_heads, target_dim=target_dim),
    }

    for k in models:
        models[k] = models[k].to(device)

    train_actual = y_scaler.inverse_transform(trainY.numpy()).reshape(-1)
    test_actual = y_scaler.inverse_transform(testY.numpy()).reshape(-1)

    train_preds: Dict[str, np.ndarray] = {}
    test_preds: Dict[str, np.ndarray] = {}
    metrics_rows = []

    for model_name in ["LSTM", "sLSTM", "mLSTM", "xLSTM"]:
        model = models[model_name]
        print(f"\n[Train] {model_name}")
        train_model(model, model_name, train_loader, device, args.epochs, args.lr, args.weight_decay)

        train_pred_scaled = evaluate_model(model, train_eval_loader, device=device)
        test_pred_scaled = evaluate_model(model, test_loader, device=device)

        train_pred = y_scaler.inverse_transform(train_pred_scaled).reshape(-1)
        test_pred = y_scaler.inverse_transform(test_pred_scaled).reshape(-1)

        train_preds[model_name] = train_pred
        test_preds[model_name] = test_pred

        row = {
            "model": model_name,
            "train_MAE": mae(train_actual, train_pred),
            "train_MAPE(%)": mape(train_actual, train_pred),
            "train_R2": r2_score_np(train_actual, train_pred),
            "test_MAE": mae(test_actual, test_pred),
            "test_MAPE(%)": mape(test_actual, test_pred),
            "test_R2": r2_score_np(test_actual, test_pred),
            "test_DA": directional_accuracy(test_actual, test_pred)
        }
        metrics_rows.append(row)

    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df["model"] = pd.Categorical(metrics_df["model"], categories=["LSTM", "sLSTM", "mLSTM", "xLSTM"], ordered=True)
    metrics_df = metrics_df.sort_values("model").reset_index(drop=True)

    print("\n[Metrics] MAE / MAPE / R^2 / DA")
    with pd.option_context("display.max_columns", None, "display.width", 200):
        print(metrics_df)

    boundary_date = testY_dates.iloc[0]

    for model_name in ["LSTM", "sLSTM", "mLSTM", "xLSTM"]:
        all_dates = pd.concat([trainY_dates, testY_dates], axis=0).reset_index(drop=True)

        all_train_actual = train_actual
        all_train_pred = train_preds[model_name]
        all_test_actual = test_actual
        all_test_pred = test_preds[model_name]

        y_train_actual = np.concatenate([all_train_actual, np.full(len(all_test_actual), np.nan)])
        y_train_pred   = np.concatenate([all_train_pred,   np.full(len(all_test_pred),   np.nan)])
        y_test_actual  = np.concatenate([np.full(len(all_train_actual), np.nan), all_test_actual])
        y_test_pred    = np.concatenate([np.full(len(all_train_pred),   np.nan), all_test_pred])

        plt.figure(figsize=(12, 5))
        plt.plot(all_dates, y_train_actual, label="Train Actual", linewidth=2)
        plt.plot(all_dates, y_train_pred,   label="Train Pred",   linewidth=1.6)
        plt.plot(all_dates, y_test_actual,  label="Test Actual",  linewidth=2)
        plt.plot(all_dates, y_test_pred,    label="Test Pred",    linewidth=1.6)

        plt.axvline(boundary_date, linestyle="--")
        plt.title(f"{model_name}: Train/Test Actual vs Predicted")
        plt.xlabel("Date")
        plt.ylabel(args.target_col)
        plt.legend()
        plt.grid(True)

        fig_path = os.path.join(args.out_dir, f"{model_name}_multivar_train_test.png")
        plt.savefig(fig_path, dpi=200, bbox_inches="tight")
        plt.close()
        print(f"[Saved] {fig_path}")


if __name__ == "__main__":

    main()
