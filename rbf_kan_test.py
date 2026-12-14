import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler


# =====================================================================
# 1. RBF-KAN ARCHITECTURE
# =====================================================================
class RBFKANLayer(nn.Module):
    def __init__(self, in_features, out_features, grid_min=-2.5, grid_max=2.5, num_grids=8):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.num_grids = num_grids

        grid = torch.linspace(grid_min, grid_max, num_grids)
        self.register_buffer("grid", grid)
        self.denominator = (grid_max - grid_min) / (num_grids - 1)

        self.rbf_weight = nn.Parameter(torch.empty(out_features, in_features * num_grids))
        self.base_weight = nn.Parameter(torch.empty(out_features, in_features))
        self.base_activation = nn.SiLU()

        nn.init.kaiming_uniform_(self.base_weight, a=np.sqrt(5))
        nn.init.trunc_normal_(self.rbf_weight, mean=0.0, std=0.1)

    def forward(self, x):
        diff = (x.unsqueeze(-1) - self.grid) / self.denominator
        rbf_bases = torch.exp(-diff.pow(2)).reshape(x.shape[0], -1)
        
        rbf_out = F.linear(rbf_bases, self.rbf_weight)
        base_out = F.linear(self.base_activation(x), self.base_weight)
        return rbf_out + base_out


class RBFKAN(nn.Module):
    def __init__(self, layers_hidden, grid_range=(-2.5, 2.5), num_grids=8):
        super().__init__()
        self.layers = nn.ModuleList([
            RBFKANLayer(in_d, out_d, grid_range[0], grid_range[1], num_grids)
            for in_d, out_d in zip(layers_hidden[:-1], layers_hidden[1:])
        ])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


# =====================================================================
# 2. B-SPLINE KAN ARCHITECTURE
# =====================================================================
class BSplineKANLayer(nn.Module):
    def __init__(self, in_features, out_features, grid_size=5, spline_order=3, grid_range=(-2.5, 2.5)):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size
        self.spline_order = spline_order

        h = (grid_range[1] - grid_range[0]) / grid_size
        grid = (
            torch.arange(-spline_order, grid_size + spline_order + 1) * h
            + grid_range[0]
        ).expand(in_features, -1).contiguous()
        self.register_buffer("grid", grid)

        self.base_weight = nn.Parameter(torch.empty(out_features, in_features))
        self.spline_weight = nn.Parameter(
            torch.empty(out_features, in_features, grid_size + spline_order)
        )
        self.base_activation = nn.SiLU()

        nn.init.kaiming_uniform_(self.base_weight, a=np.sqrt(5))
        nn.init.trunc_normal_(self.spline_weight, mean=0.0, std=0.1)

    def b_splines(self, x):
        grid = self.grid
        x = x.unsqueeze(-1)
        bases = ((x >= grid[:, :-1]) & (x < grid[:, 1:])).to(x.dtype)

        for k in range(1, self.spline_order + 1):
            left_num = x - grid[:, : -(k + 1)]
            left_den = grid[:, k:-1] - grid[:, : -(k + 1)]
            right_num = grid[:, k + 1 :] - x
            right_den = grid[:, k + 1 :] - grid[:, 1:(-k)]

            bases = (left_num / left_den) * bases[:, :, :-1] + (
                right_num / right_den
            ) * bases[:, :, 1:]

        return bases.contiguous()

    def forward(self, x):
        base_out = F.linear(self.base_activation(x), self.base_weight)
        splines = self.b_splines(x).view(x.size(0), -1)
        spline_out = F.linear(splines, self.spline_weight.view(self.out_features, -1))
        return base_out + spline_out


class BSplineKAN(nn.Module):
    def __init__(self, layers_hidden, grid_size=5, spline_order=3, grid_range=(-2.5, 2.5)):
        super().__init__()
        self.layers = nn.ModuleList([
            BSplineKANLayer(in_d, out_d, grid_size, spline_order, grid_range)
            for in_d, out_d in zip(layers_hidden[:-1], layers_hidden[1:])
        ])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


# =====================================================================
# 3. UNIFIED BENCHMARKING PIPELINE
# =====================================================================
def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_and_evaluate(model, name, train_loader, X_test, y_test, device, epochs=80):
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=10
    )
    criterion = nn.MSELoss()

    best_test_rmse = float("inf")
    start_time = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            optimizer.zero_grad()
            preds = model(batch_X)
            loss = criterion(preds, batch_y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * batch_X.size(0)

        train_rmse = np.sqrt(train_loss / len(train_loader.dataset))

        model.eval()
        with torch.no_grad():
            test_preds = model(X_test.to(device))
            test_mse = criterion(test_preds, y_test.to(device)).item()
            test_rmse = np.sqrt(test_mse)

        best_test_rmse = min(best_test_rmse, test_rmse)
        scheduler.step(test_rmse)

    # Synchronize GPU before stopping timer for accurate benchmarking
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_time = time.perf_counter() - start_time

    return {
        "Model": name,
        "Params": count_parameters(model),
        "Final Train RMSE": train_rmse,
        "Final Test RMSE": test_rmse,
        "Best Test RMSE": best_test_rmse,
        "Time (s)": elapsed_time,
    }


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running benchmark on device: {device}\n")

    # 1. Generate identical synthetic tabular data (Replace this block with your NBA parquet/csv)
    np.random.seed(42)
    X_raw = np.random.randn(2000, 30).astype(np.float32)
    y_raw = (
        0.5 * X_raw[:, 0]
        - 0.3 * np.sin(X_raw[:, 1])
        + 0.2 * (X_raw[:, 2] ** 2)
        + np.random.normal(0, 0.2, 2000)
    ).astype(np.float32)

    split = 1600
    scaler_X = StandardScaler()
    X_train = torch.tensor(scaler_X.fit_transform(X_raw[:split]), dtype=torch.float32)
    X_test = torch.tensor(scaler_X.transform(X_raw[split:]), dtype=torch.float32)

    y_train = torch.tensor(y_raw[:split], dtype=torch.float32).unsqueeze(1)
    y_test = torch.tensor(y_raw[split:], dtype=torch.float32).unsqueeze(1)

    # 2. Initialize both models with identical seeds & parameter counts
    torch.manual_seed(42)
    rbf_model = RBFKAN(layers_hidden=[30, 16, 1], grid_range=(-2.5, 2.5), num_grids=8)

    torch.manual_seed(42)
    bspline_model = BSplineKAN(layers_hidden=[30, 16, 1], grid_size=5, spline_order=3, grid_range=(-2.5, 2.5))

    # 3. Run Benchmarks (using identical batch shuffling via generator)
    results = []
    for model, name in [(rbf_model, "RBF-KAN"), (bspline_model, "B-Spline KAN")]:
        g = torch.Generator().manual_seed(42)
        train_loader = DataLoader(
            TensorDataset(X_train, y_train), batch_size=64, shuffle=True, generator=g
        )
        res = train_and_evaluate(model, name, train_loader, X_test, y_test, device, epochs=80)
        results.append(res)

    # 4. Print Side-by-Side Comparison Table
    header = f"{'Model':<15} | {'Params':<8} | {'Train RMSE':<12} | {'Test RMSE':<12} | {'Best Test':<12} | {'Time (s)':<8}"
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r['Model']:<15} | {r['Params']:<8} | {r['Final Train RMSE']:<12.4f} | "
            f"{r['Final Test RMSE']:<12.4f} | {r['Best Test RMSE']:<12.4f} | {r['Time (s)']:<8.2f}"
        )