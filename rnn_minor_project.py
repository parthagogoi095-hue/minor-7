import os
import random
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score


# ---------------------------------------------------------------------------
# 1. REPRODUCIBILITY & DEVICE CONFIGURATION
# ---------------------------------------------------------------------------
def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# 2. SEQUENTIAL DATASET GENERATION & LEAKAGE-FREE PREPARATION
# ---------------------------------------------------------------------------
def generate_temporal_sensor_data(n_steps: int = 6000, seed: int = 42) -> np.ndarray:
    """
    Generates a synthetic sequential sensor/power-load signal with:
    - High-frequency daily cycle
    - Low-frequency weekly/seasonal modulation (long-term dependency)
    - Nonlinear autoregressive state memory
    - Gaussian measurement noise
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n_steps, dtype=np.float32)

    daily_cycle = 1.5 * np.sin(2 * np.pi * t / 24.0)
    weekly_cycle = 1.0 * np.cos(2 * np.pi * t / 168.0)
    long_wave = 0.8 * np.sin(2 * np.pi * t / 400.0 + 0.5)
    trend = 0.0003 * t

    # Nonlinear delayed memory component (requires retaining past context)
    delayed_memory = np.zeros(n_steps, dtype=np.float32)
    for i in range(40, n_steps):
        delayed_memory[i] = 0.45 * np.tanh(daily_cycle[i - 24] + weekly_cycle[i - 40])

    noise = rng.normal(0.0, 0.22, size=n_steps).astype(np.float32)
    signal = daily_cycle + weekly_cycle + long_wave + trend + delayed_memory + noise
    return signal.reshape(-1, 1)


def create_sliding_windows(series: np.ndarray, seq_len: int, horizon: int = 1):
    """Converts a 1D/2D continuous sequence into (X, y) supervised windows."""
    X, y = [], []
    for i in range(len(series) - seq_len - horizon + 1):
        X.append(series[i : i + seq_len])
        y.append(series[i + seq_len + horizon - 1])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


def prepare_dataloaders(
    series: np.ndarray,
    seq_len: int = 48,
    horizon: int = 1,
    batch_size: int = 64,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
):
    """
    Performs strict chronological splitting BEFORE scaling or windowing
    to completely eliminate data leakage.
    """
    n = len(series)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    train_raw = series[:train_end]
    val_raw = series[train_end:val_end]
    test_raw = series[val_end:]

    # Fit scaler strictly on training split
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_raw)
    val_scaled = scaler.transform(val_raw)
    test_scaled = scaler.transform(test_raw)

    X_train, y_train = create_sliding_windows(train_scaled, seq_len, horizon)
    X_val, y_val = create_sliding_windows(val_scaled, seq_len, horizon)
    X_test, y_test = create_sliding_windows(test_scaled, seq_len, horizon)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val)),
        batch_size=batch_size,
        shuffle=False,
    )
    test_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_test), torch.from_numpy(y_test)),
        batch_size=batch_size,
        shuffle=False,
    )

    return train_loader, val_loader, test_loader, scaler


# ---------------------------------------------------------------------------
# 3. MODEL ARCHITECTURES (NON-RECURRENT BASELINE VS. RECURRENT VARIANTS)
# ---------------------------------------------------------------------------
class MLPBaseline(nn.Module):
    """Non-recurrent baseline flattening temporal steps into a static vector."""

    def __init__(self, seq_len: int, input_dim: int = 1, hidden_dim: int = 64, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(seq_len * input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SequenceForecaster(nn.Module):
    """Unified wrapper supporting Vanilla RNN, LSTM, and GRU architectures."""

    def __init__(
        self,
        arch: str = "LSTM",
        input_dim: int = 1,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.arch = arch.upper()
        rnn_dropout = dropout if num_layers > 1 else 0.0

        if self.arch == "RNN":
            self.rnn = nn.RNN(
                input_dim, hidden_dim, num_layers=num_layers, batch_first=True, dropout=rnn_dropout
            )
        elif self.arch == "LSTM":
            self.rnn = nn.LSTM(
                input_dim, hidden_dim, num_layers=num_layers, batch_first=True, dropout=rnn_dropout
            )
        elif self.arch == "GRU":
            self.rnn = nn.GRU(
                input_dim, hidden_dim, num_layers=num_layers, batch_first=True, dropout=rnn_dropout
            )
        else:
            raise ValueError(f"Unsupported architecture: {arch}")

        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(x)
        last_hidden = out[:, -1, :]
        return self.fc(self.dropout(last_hidden))


# ---------------------------------------------------------------------------
# 4. TRAINING STRATEGY (GRADIENT CLIPPING, LR SCHEDULING & DIAGNOSTICS)
# ---------------------------------------------------------------------------
def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 25,
    lr: float = 1e-3,
    clip_norm: float = 1.0,
):
    model = model.to(DEVICE)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )

    history = {"train_loss": [], "val_loss": [], "grad_norm": []}
    best_val_loss = float("inf")
    best_weights = None

    for epoch in range(1, epochs + 1):
        model.train()
        batch_losses = []
        batch_grad_norms = []

        for X_b, y_b in train_loader:
            X_b, y_b = X_b.to(DEVICE), y_b.to(DEVICE)
            optimizer.zero_grad()
            preds = model(X_b)
            loss = criterion(preds, y_b)
            loss.backward()

            # Compute pre-clipping total L2 gradient norm to monitor vanishing/exploding behavior
            total_norm = nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_norm)
            batch_grad_norms.append(float(total_norm.item()))

            optimizer.step()
            batch_losses.append(loss.item())

        # Validation pass
        model.eval()
        val_losses = []
        with torch.no_grad():
            for X_v, y_v in val_loader:
                X_v, y_v = X_v.to(DEVICE), y_v.to(DEVICE)
                val_losses.append(criterion(model(X_v), y_v).item())

        train_loss = float(np.mean(batch_losses))
        val_loss = float(np.mean(val_losses))
        mean_grad = float(np.mean(batch_grad_norms))

        scheduler.step(val_loss)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["grad_norm"].append(mean_grad)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_weights is not None:
        model.load_state_dict(best_weights)

    return model, history


# ---------------------------------------------------------------------------
# 5. EMPIRICAL EVALUATION & ERROR / SEQUENCE LENGTH ANALYSIS
# ---------------------------------------------------------------------------
def evaluate_model(model: nn.Module, test_loader: DataLoader, scaler: StandardScaler):
    model.eval()
    preds_list, targets_list = [], []
    with torch.no_grad():
        for X_t, y_t in test_loader:
            X_t = X_t.to(DEVICE)
            preds_list.append(model(X_t).cpu().numpy())
            targets_list.append(y_t.numpy())

    preds_scaled = np.vstack(preds_list)
    targets_scaled = np.vstack(targets_list)

    # Inverse transform back to original physical units
    preds = scaler.inverse_transform(preds_scaled).ravel()
    targets = scaler.inverse_transform(targets_scaled).ravel()

    mae = mean_absolute_error(targets, preds)
    rmse = root_mean_squared_error(targets, preds)
    r2 = r2_score(targets, preds)

    return {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "preds": preds,
        "targets": targets,
        "abs_errors": np.abs(targets - preds),
    }


def run_sequence_length_ablation(series: np.ndarray, seq_lengths=(12, 36, 72, 120), epochs: int = 18):
    """
    Evaluates how Vanilla RNN vs. LSTM vs. GRU handle increasing sequence lengths,
    highlighting vanishing gradients and long-term dependency retention.
    """
    results = {arch: [] for arch in ["RNN", "LSTM", "GRU"]}
    print("
--- Running Sequence Length Sensitivity & Vanishing Gradient Analysis ---")
    for seq_len in seq_lengths:
        train_loader, val_loader, test_loader, scaler = prepare_dataloaders(
            series, seq_len=seq_len, batch_size=64
        )
        for arch in ["RNN", "LSTM", "GRU"]:
            set_seed(42)
            model = SequenceForecaster(arch=arch, hidden_dim=64, num_layers=2, dropout=0.2)
            model, _ = train_model(model, train_loader, val_loader, epochs=epochs, clip_norm=1.0)
            metrics = evaluate_model(model, test_loader, scaler)
            results[arch].append(metrics["RMSE"])
            print(f"SeqLen={seq_len:3d} | {arch:4s} | Test RMSE: {metrics['RMSE']:.4f}")
    return seq_lengths, results


def plot_diagnostics(histories: dict, eval_results: dict, seq_lengths, ablation_results: dict):
    os.makedirs("outputs", exist_ok=True)

    # Figure 1: Learning Curves & Gradient Norms
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for name, hist in histories.items():
        axes[0].plot(hist["val_loss"], label=f"{name} (Val MSE)")
        axes[1].plot(hist["grad_norm"], label=f"{name} (Grad L2)")

    axes[0].set_title("Validation Loss Curves")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("MSE Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].set_title("Pre-Clip Gradient Norms (Gradient Flow)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("L2 Norm")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("outputs/training_and_gradient_diagnostics.png", dpi=150)
    plt.close()

    # Figure 2: Predictions vs Ground Truth & Sequence Length Ablation
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    sample_slice = slice(0, 200)
    targets = eval_results["LSTM"]["targets"][sample_slice]
    axes[0].plot(targets, label="Ground Truth", color="black", linewidth=1.5)
    for name in ["MLP_Baseline", "RNN", "LSTM", "GRU"]:
        axes[0].plot(
            eval_results[name]["preds"][sample_slice],
            label=name,
            alpha=0.8,
            linestyle="--" if name == "MLP_Baseline" else "-",
        )
    axes[0].set_title("Test Set Forecast Comparison (First 200 Steps)")
    axes[0].set_xlabel("Time Step")
    axes[0].set_ylabel("Signal Amplitude")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    for arch, rmses in ablation_results.items():
        axes[1].plot(seq_lengths, rmses, marker="o", label=arch)
    axes[1].set_title("Long-Term Dependency Retention (RMSE vs. Sequence Length)")
    axes[1].set_xlabel("Input Sequence Window Length")
    axes[1].set_ylabel("Test RMSE (Lower is Better)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("outputs/forecast_and_sequence_ablation.png", dpi=150)
    plt.close()


# ---------------------------------------------------------------------------
# 6. MAIN EXECUTION PIPELINE
# ---------------------------------------------------------------------------
def main():
    set_seed(42)
    print(f"Running RNN Minor Project Pipeline on device: {DEVICE}")

    # Step 1: Load/Generate sequential dataset
    series = generate_temporal_sensor_data(n_steps=6000, seed=42)
    seq_len = 48
    train_loader, val_loader, test_loader, scaler = prepare_dataloaders(
        series, seq_len=seq_len, horizon=1, batch_size=64
    )

    # Step 2: Define models for fair baseline & architectural comparison
    models = {
        "MLP_Baseline": MLPBaseline(seq_len=seq_len, hidden_dim=64, dropout=0.2),
        "RNN": SequenceForecaster(arch="RNN", hidden_dim=64, num_layers=2, dropout=0.2),
        "LSTM": SequenceForecaster(arch="LSTM", hidden_dim=64, num_layers=2, dropout=0.2),
        "GRU": SequenceForecaster(arch="GRU", hidden_dim=64, num_layers=2, dropout=0.2),
    }

    histories = {}
    eval_results = {}

    print("
--- Training & Evaluating Models (SeqLen = 48) ---")
    print(f"{'Model':<15} | {'MAE':<10} | {'RMSE':<10} | {'R^2':<10} | {'Max Failure Err':<15}")
    print("-" * 68)

    for name, model in models.items():
        set_seed(42)
        trained_model, hist = train_model(
            model, train_loader, val_loader, epochs=25, lr=1e-3, clip_norm=1.0
        )
        metrics = evaluate_model(trained_model, test_loader, scaler)
        histories[name] = hist
        eval_results[name] = metrics

        # Identify worst failure case index
        worst_idx = int(np.argmax(metrics["abs_errors"]))
        worst_err = metrics["abs_errors"][worst_idx]
        print(
            f"{name:<15} | {metrics['MAE']:<10.4f} | {metrics['RMSE']:<10.4f} | "
            f"{metrics['R2']:<10.4f} | {worst_err:<15.4f} (idx={worst_idx})"
        )

    # Step 3: Sequence-length sensitivity & vanishing gradient study
    seq_lengths, ablation_results = run_sequence_length_ablation(
        series, seq_lengths=(12, 36, 72, 120), epochs=18
    )

    # Step 4: Save diagnostic charts for project report
    plot_diagnostics(histories, eval_results, seq_lengths, ablation_results)
    print("
Saved diagnostic plots to ./outputs/ directory.")


if __name__ == "__main__":
    main()
