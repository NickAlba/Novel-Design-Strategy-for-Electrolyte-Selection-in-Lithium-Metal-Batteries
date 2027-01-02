# -*- coding: utf-8 -*-
"""
LOOCV evaluation of ionic-conductivity regression models only.

Performs LOOCV separately for sigma and log10(sigma), fitting the target
scaler within each fold. Saves out-of-fold predictions, metrics and plots.

"""

import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import LeaveOneOut
from sklearn.preprocessing import MinMaxScaler, StandardScaler, PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error


# 1. Configuration
BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "optimization_dataset.csv"
OUTPUT_DIR = BASE_DIR / "LOOCV_results"
PLOT_DIR = OUTPUT_DIR / "plots"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.size"] = 13


# 2. Load dataset
if not CSV_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {CSV_PATH}. Place optimization_dataset.csv "
        "in the same folder as this script."
    )

df = pd.read_csv(CSV_PATH, sep=";")
required = ["PVDF-HFP%", "Jeff%", "LiTFSI%", "sigma"]
missing = [column for column in required if column not in df.columns]
if missing:
    raise ValueError(f"Missing required CSV columns: {missing}")

# Convert composition percentages to fractions, as in the original script.
X = df[["PVDF-HFP%", "Jeff%", "LiTFSI%"]].to_numpy(dtype=float) / 100.0
sigma = df["sigma"].to_numpy(dtype=float)

# log10(sigma) is defined only for positive conductivity values.
log_sigma = np.full(sigma.shape, np.nan, dtype=float)
positive = np.isfinite(sigma) & (sigma > 0)
log_sigma[positive] = np.log10(sigma[positive])

targets = {
    "sigma": sigma,
    "log_sigma": log_sigma,
}


# 3. Regression models
models = {
    "Linear": LinearRegression(),
    "Poly-2": make_pipeline(
        StandardScaler(),
        PolynomialFeatures(degree=2, include_bias=False),
        LinearRegression(),
    ),
    "RF": RandomForestRegressor(
        n_estimators=300,
        max_depth=None,
        random_state=1,
    ),
    "SVR_RBF": make_pipeline(
        StandardScaler(),
        SVR(kernel="rbf", C=100, gamma=0.1, epsilon=0.1),
    ),
    "GPR": make_pipeline(
        StandardScaler(),
        GaussianProcessRegressor(
            kernel=ConstantKernel(1.0, (1e-3, 1e3))
            * RBF(10, (1e-2, 1e2)),
            n_restarts_optimizer=9,
            random_state=1,
        ),
    ),
}

# PySR is optional. Serial deterministic execution is specified to improve
# reproducibility; it can make the LOOCV calculation substantially slower.
try:
    from pysr import PySRRegressor

    models["PySR"] = PySRRegressor(
        niterations=100,
        binary_operators=["+", "-", "*", "/"],
        maxsize=12,
        parsimony=1e-3,
        model_selection="best",
        population_size=500,
        ncycles_per_iteration=100,
        verbosity=0,
        progress=False,
        output_jax_format=False,
        temp_equation_file=True,
        random_state=42,
        deterministic=True,
        procs=0, 
        multithreading=False,
    )
except ImportError:
    print("PySR is not installed; symbolic regression will be skipped.")


# 4. LOOCV
def run_loocv(model, X_data, y_data):
    """Return one out-of-fold prediction per sample, in original target units."""
    loo = LeaveOneOut()
    predictions = np.full(len(y_data), np.nan, dtype=float)
    start = time.perf_counter()

    for train_idx, test_idx in loo.split(X_data):
        # Fit normalization using only the training targets in this fold.
        fold_scaler = MinMaxScaler()
        y_train_scaled = fold_scaler.fit_transform(
            y_data[train_idx].reshape(-1, 1)
        ).ravel()

        fold_model = deepcopy(model)
        fold_model.fit(X_data[train_idx], y_train_scaled)

        pred_scaled = fold_model.predict(X_data[test_idx])
        predictions[test_idx] = fold_scaler.inverse_transform(
            np.asarray(pred_scaled).reshape(-1, 1)
        ).ravel()

    return predictions, time.perf_counter() - start


# 5. Evaluate each model for each target
all_metrics = []
all_predictions = []

print("\n" + "=" * 65)
print("LOOCV evaluation of ionic-conductivity regression models")
print("=" * 65)

for target_name, y_all in targets.items():
    valid_mask = np.isfinite(y_all) & np.all(np.isfinite(X), axis=1)
    X_valid = X[valid_mask]
    y_valid = y_all[valid_mask]
    original_rows = np.flatnonzero(valid_mask)

    if len(y_valid) < 3:
        print(f"Skipping {target_name}: fewer than three valid samples.")
        continue

    print(f"\nTarget: {target_name} ({len(y_valid)} valid samples)")

    for model_name, model in models.items():
        print(f"  {model_name}: ", end="", flush=True)
        y_pred, elapsed = run_loocv(model, X_valid, y_valid)

        r2 = r2_score(y_valid, y_pred)
        rmse = np.sqrt(mean_squared_error(y_valid, y_pred))
        mae = mean_absolute_error(y_valid, y_pred)

        all_metrics.append({
            "Target": target_name,
            "Model": model_name,
            "R2": r2,
            "RMSE": rmse,
            "MAE": mae,
            "Time_sec": elapsed,
            "N_samples": len(y_valid),
        })

        for i, original_row in enumerate(original_rows):
            all_predictions.append({
                "Target": target_name,
                "Model": model_name,
                "Dataset_row": int(original_row),
                "Measured": y_valid[i],
                "LOOCV_predicted": y_pred[i],
            })

        print(
            f"R2={r2:.4f}, RMSE={rmse:.4g}, MAE={mae:.4g}, "
            f"time={elapsed:.1f} s"
        )

        # Plot measured values against strictly out-of-fold predictions.
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.scatter(y_valid, y_pred, s=65, alpha=0.85)

        low = min(np.min(y_valid), np.min(y_pred))
        high = max(np.max(y_valid), np.max(y_pred))
        margin = 0.05 * (high - low) if high > low else 0.1
        limits = [low - margin, high + margin]

        ax.plot(limits, limits, "k--", linewidth=1.2)
        ax.set_xlim(limits)
        ax.set_ylim(limits)
        ax.set_aspect("equal", adjustable="box")

        if target_name == "sigma":
            axis_label = r"Conductivity (S cm$^{-1}$)"
        else:
            axis_label = r"$\log_{10}(\sigma\ /\ \mathrm{S\,cm}^{-1})$"

        ax.set_xlabel(f"Measured {axis_label}")
        ax.set_ylabel(f"LOOCV-predicted {axis_label}")
        ax.set_title(
            f"{model_name} | {target_name}\n"
            f"$R^2$={r2:.3f}, RMSE={rmse:.3g}, MAE={mae:.3g}"
        )
        fig.tight_layout()
        fig.savefig(PLOT_DIR / f"{target_name}_{model_name}_LOOCV.png", dpi=300)
        plt.close(fig)


# 6. Save metrics and out-of-fold predictions
metrics_df = pd.DataFrame(all_metrics)
if not metrics_df.empty:
    metrics_df = metrics_df.sort_values(
        ["Target", "R2"], ascending=[True, False]
    )
    metrics_path = OUTPUT_DIR / "LOOCV_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)

    print("\n" + "=" * 65)
    print("LOOCV metrics (original target scale)")
    print("=" * 65)
    print(metrics_df.to_string(index=False, float_format="%.5g"))
    print(f"\nMetrics saved to: {metrics_path}")

predictions_path = OUTPUT_DIR / "LOOCV_predictions.csv"
pd.DataFrame(all_predictions).to_csv(predictions_path, index=False)

print(f"Predictions saved to: {predictions_path}")
print(f"Plots saved to: {PLOT_DIR}")
print("\nLOOCV analysis completed.")
