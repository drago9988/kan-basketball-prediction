import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import r2_score, root_mean_squared_error, mean_absolute_error



SEED = 0
torch.manual_seed(SEED)
np.random.seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


f = lambda x: torch.exp(
    (torch.sin(torch.pi * (x[:, [0]] ** 2 + x[:, [1]] ** 2))
     + torch.sin(torch.pi * (x[:, [2]] ** 2 + x[:, [3]] ** 2))) / 2
)


def create_4d_dataset(n_train: int = 1000, n_test: int = 1000, noise_std: float = 0.0):
    rng = torch.Generator().manual_seed(SEED)
    X_train = torch.empty((n_train, 4)).uniform_(-1.0, 1.0, generator=rng)
    X_test = torch.empty((n_test, 4)).uniform_(-1.0, 1.0, generator=rng)

    y_train = f(X_train)
    if noise_std > 0.0:
        y_train = y_train + torch.normal(0.0, noise_std, size=y_train.shape, generator=rng)
    y_test = f(X_test)

    return X_train, y_train, X_test, y_test


class DeepFormulaMLP(nn.Module):
    """MLP architecture for the 4D function approximation."""
    def __init__(self, hidden_dims: list[int], activation: str = "silu"):
        super().__init__()
        act_map = {
            "relu": nn.ReLU,
            "gelu": nn.GELU,
            "silu": nn.SiLU,
            "tanh": nn.Tanh,
        }
        act_cls = act_map[activation.lower()]

        layers = []
        in_dim = 4  # 4 input variables: x0, x1, x2, x3
        for h_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, h_dim))
            layers.append(act_cls())
            in_dim = h_dim
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)



def train_mlp(
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_test: torch.Tensor,
    y_test: torch.Tensor,
    hidden_dims: list[int],
    activation: str = "silu",
    lr: float = 3e-3,
    epochs: int = 1000,
    batch_size: int = 128,
):
    train_loader = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=batch_size,
        shuffle=True,
    )
    X_test_dev = X_test.to(device)

    model = DeepFormulaMLP(hidden_dims=hidden_dims, activation=activation).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.MSELoss()

    train_losses = []
    start_time = time.time()

    for _ in range(epochs):
        model.train()
        running_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * bx.size(0)

        scheduler.step()
        train_losses.append(running_loss / X_train.size(0))

    train_time = time.time() - start_time

    model.eval()
    with torch.no_grad():
        y_pred_np = model(X_test_dev).cpu().numpy()

    y_test_np = y_test.numpy()
    rmse = float(root_mean_squared_error(y_test_np, y_pred_np))
    mae = float(mean_absolute_error(y_test_np, y_pred_np))
    r2 = float(r2_score(y_test_np, y_pred_np))

    return model, train_losses, y_pred_np, {
        "architecture": f"[4, {', '.join(map(str, hidden_dims))}, 1]",
        "activation": activation,
        "params": count_params(model),
        "test_rmse": round(rmse, 6),
        "test_mae": round(mae, 6),
        "test_r2": round(r2, 6),
        "time_s": round(train_time, 2),
    }


def plot_results(models_dict: dict):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    # Plot 1: Training MSE curves (log scale)
    for label, (model, losses, y_pred) in models_dict.items():
        axes[0].plot(losses, label=label)
    axes[0].set_yscale("log")
    axes[0].set_title("Training MSE Loss (Log Scale)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("MSE")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)

    # Plot 2 & 3: 2D cross-section fixing x2=0, x3=0
    grid_1d = torch.linspace(-1.0, 1.0, 100)
    gx, gy = torch.meshgrid(grid_1d, grid_1d, indexing="xy")
    zeros = torch.zeros_like(gx)
    slice_inputs = torch.stack([gx, gy, zeros, zeros], dim=-1).reshape(-1, 4)

    z_true = f(slice_inputs).reshape(100, 100).numpy()
    best_label = list(models_dict.keys())[-1]
    best_model = models_dict[best_label][0]

    best_model.eval()
    with torch.no_grad():
        z_pred = best_model(slice_inputs.to(device)).cpu().reshape(100, 100).numpy()

    c1 = axes[1].contourf(gx.numpy(), gy.numpy(), z_true, levels=30, cmap="viridis")
    fig.colorbar(c1, ax=axes[1])
    axes[1].set_title("Ground Truth Slice (x₂=0, x₃=0)")
    axes[1].set_xlabel("x₀")
    axes[1].set_ylabel("x₁")

    c2 = axes[2].contourf(gx.numpy(), gy.numpy(), z_pred, levels=30, cmap="viridis")
    fig.colorbar(c2, ax=axes[2])
    axes[2].set_title(f"{best_label} Slice")
    axes[2].set_xlabel("x₀")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    X_train, y_train, X_test, y_test = create_4d_dataset(n_train=1000, n_test=1000, noise_std=0.0)

    configs = [
        {"hidden_dims": [12, 8],      "activation": "silu", "epochs": 1000},  # ~173 params (matches [4, 2, 1, 1] KAN)
        {"hidden_dims": [32, 32],     "activation": "silu", "epochs": 1000},  # ~1,249 params
        {"hidden_dims": [64, 64, 32], "activation": "silu", "epochs": 1000},  # ~6,593 params
        {"hidden_dims": [64, 64, 32], "activation": "relu", "epochs": 1000},  # ReLU comparison at same depth
    ]

    summary = []
    trained = {}

    for cfg in configs:
        model, losses, y_pred, metrics = train_mlp(
            X_train, y_train, X_test, y_test,
            hidden_dims=cfg["hidden_dims"],
            activation=cfg["activation"],
            epochs=cfg["epochs"],
        )
        summary.append(metrics)
        label = f"{metrics['architecture']} ({cfg['activation']})"
        trained[label] = (model, losses, y_pred)

    print("\n=== 4-Variable Deep Formula Benchmark: MLP ===")
    print(pd.DataFrame(summary).to_string(index=False))
    plot_results(trained)