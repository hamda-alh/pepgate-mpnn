
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch_geometric.loader import DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from model import MolecularMPNN
from train import load_experiment_a, get_target_stats, make_graphs, fit_model
from metrics import regression_metrics


def predict(model, loader, device, mean, std):
    """Return experimental and predicted PAMPA values."""
    model.eval()
    actual, predicted = [], []

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)

            output = model(batch) * std + mean

            actual.extend(batch.y_raw.cpu().numpy())
            predicted.extend(output.cpu().numpy())

    return np.array(actual), np.array(predicted)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # Experiment settings
    seed = args.seed
    batch_size = 32
    learning_rate = 0.001
    max_epochs = 200
    patience = 25

    torch.manual_seed(seed)
    np.random.seed(seed)

    # Automatically select CPU or GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Device:", device, flush=True)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0), flush=True)

    # Load Experiment A
    train, val = load_experiment_a()
    mean, std = get_target_stats(train)

    train_graphs = make_graphs(train, mean, std)
    val_graphs = make_graphs(val, mean, std)

    # Shuffled loader for training
    train_loader = DataLoader(
        train_graphs, 
        batch_size=batch_size, 
        shuffle=True,
        generator = torch.Generator().manual_seed(seed)
    )

    # Non-shuffled loaders for evaluation
    train_eval_loader = DataLoader(
        train_graphs, batch_size=batch_size, shuffle=False
    )
    val_loader = DataLoader(
        val_graphs, batch_size=batch_size, shuffle=False
    )

    print("Training records:", len(train_graphs), flush=True)
    print("Validation records:", len(val_graphs), flush=True)

    # Initialize model
    model = MolecularMPNN().to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate
    )

    name = f"A_base_seed{seed}"
    model_dir = ROOT / "models" / "mpnn"
    result_dir = ROOT / "results" / "mpnn"

    model_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)

    checkpoint = model_dir / f"{name}.pt"

    # Train model and monitor both training and validation MAE
    history = fit_model(
        model, train_loader, val_loader, optimizer,
        device, mean, std,
        max_epochs=max_epochs,
        patience=patience,
        checkpoint_path=checkpoint,
        train_eval_loader=train_eval_loader
    )

    history.to_csv(
        result_dir / f"{name}_history.csv", index=False
    )

    # Reload best validation checkpoint
    saved = torch.load(
        checkpoint, map_location=device, weights_only=True
    )
    model.load_state_dict(saved["model_state_dict"])

    # Evaluate on original PAMPA scale
    y_train, pred_train = predict(
        model, train_eval_loader, device, mean, std
    )
    y_val, pred_val = predict(
        model, val_loader, device, mean, std
    )

    metrics = pd.DataFrame({
        "Train": regression_metrics(y_train, pred_train),
        "Validation": regression_metrics(y_val, pred_val)
    }).T

    print("\nFinal regression metrics:")
    print(metrics.round(4).to_string(), flush=True)

    metrics.to_csv(result_dir / f"{name}_metrics.csv")

    # Save validation predictions
    predictions = val[
        ["Source", "Structurally_Unique_ID", "PAMPA"]
    ].copy()

    predictions["predicted_PAMPA"] = pred_val

    predictions.to_csv(
        result_dir / f"{name}_predictions.csv",
        index=False
    )

    # Save experiment settings
    config = {
        "experiment": "A",
        "features": "base",
        "seed": seed,
        "hidden_dim": 128,
        "num_layers": 3,
        "dropout": 0.1,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "max_epochs": max_epochs,
        "patience": patience,
        "best_epoch": saved["best_epoch"],
        "target_mean": mean,
        "target_std": std,
    }

    with open(result_dir / f"{name}_config.json", "w") as f:
        json.dump(config, f, indent=2)

    print("\nModel and results saved successfully.", flush=True)


if __name__ == "__main__":
    main()
