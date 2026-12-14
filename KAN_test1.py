import kan
import torch
import numpy as np
import matplotlib.pyplot as plt

# Prevent pykan 0.0.5's legacy torch.FloatTensor(np.float64) crash on newer PyTorch/NumPy
_orig_float_tensor = torch.FloatTensor
torch.FloatTensor = lambda *args, **kwargs: (
    torch.as_tensor(args[0], dtype=torch.float32) if len(args) == 1 else _orig_float_tensor(*args, **kwargs)
)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print("Running on:", device)

# 1. Ορισμός της 4D συνάρτησης-στόχου και δημιουργία dataset
f = lambda x: torch.exp((torch.sin(torch.pi*(x[:,[0]]**2 + x[:,[1]]**2)) + torch.sin(torch.pi*(x[:,[2]]**2 + x[:,[3]]**2))) / 2)
dataset = kan.create_dataset(f, n_var=4, train_num=3000, device=device)

# 2. Αρχικοποίηση μοντέλου
model = kan.KAN(width=[4, 2, 1, 1], grid=3, k=3, seed=0, noise_scale=0.5, grid_eps=1.0, device=device)

grids = [3, 5, 10, 20, 50]
train_rmse = []
test_rmse = []
best_model = None
best_test_loss = float('inf')

# 3. Εκπαίδευση και Grid Refinement
for i in range(len(grids)):
    if i == 0:
        results = model.train(dataset, opt="LBFGS", steps=50, lamb=0.001, lamb_entropy=2.0)
    else:
        model = kan.KAN(
            width=[4, 2, 1, 1],
            grid=grids[i],
            k=3,
            seed=0,
            noise_scale=0.5,
            grid_eps=1.0,
            device=device
        ).initialize_from_another_model(model, dataset['train_input'])
        
        results = model.train(dataset, opt="LBFGS", steps=50, lamb=0.0, grid_update_num=30)
        
    tr_loss = float(results['train_loss'][-1])
    te_loss = float(results['test_loss'][-1])
    train_rmse.append(tr_loss)
    test_rmse.append(te_loss)
    
    # Αποθήκευση του καλύτερου μοντέλου (π.χ. grid=20) για καθαρό network plot
    if te_loss < best_test_loss:
        best_test_loss = te_loss
        best_model = model

print("Training RMSE:", train_rmse)
print("Testing RMSE:", test_rmse)

# =====================================================================
# PLOT 1: Νόμος Κλιμάκωσης (Neural Scaling Law N^-4)
# =====================================================================
n_params = np.array(grids) * (4*2 + 2*1 + 1*1)

plt.figure(figsize=(8, 5))
plt.plot(n_params, train_rmse, marker="o", linewidth=2, label="Train RMSE")
plt.plot(n_params, test_rmse, marker="s", linewidth=2, label="Test RMSE")
plt.plot(n_params, 10000 * n_params**(-4.), color="black", ls="--", linewidth=1.5, label=r"Theoretical $N^{-4}$")

plt.xscale('log')
plt.yscale('log')
plt.xlabel('Number of Spline Parameters ($N$)', fontsize=11)
plt.ylabel('RMSE (Log Scale)', fontsize=11)
plt.title('KAN Neural Scaling Law ($Example\_3$)', fontsize=12)
plt.grid(True, which="both", ls=":", alpha=0.6)
plt.legend(loc="lower left")
plt.tight_layout()
plt.savefig("kan_scaling_law.png", dpi=300) # Αποθηκεύεται σε υψηλή ανάλυση για τη διπλωματική
plt.show()

# =====================================================================
# PLOT 2: Οπτικοποίηση Δικτύου & Εκπαιδευμένων Splines (Best Grid)
# =====================================================================
# Στο pykan 0.0.5 απαιτείται ένα forward pass πριν το .plot() ώστε να υπολογιστούν τα μεγέθη των ενεργοποιήσεων
best_model(dataset['train_input'])
best_model.plot(beta=100, scale=0.8)
plt.savefig("kan_architecture.png", dpi=300, bbox_inches="tight")
plt.show()