
from pathlib import Path

import pandas as pd
import torch

from graph import smiles_to_data


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed"


def load_experiment_a():
    """Load the frozen training and validation data for Experiment A."""

    peptides = pd.read_csv(DATA_DIR / "peptides.csv")
    splits = pd.read_csv(DATA_DIR / "identity_split_v1.csv")

    data = peptides.merge(
        splits,
        on="Structurally_Unique_ID",
        how="left",
        validate="many_to_one"
    )

    assert data["split"].notna().all()

    train = data[data["split"] == "train"].copy()
    val = data[data["split"] == "val"].copy()

    for df in [train, val]:
        assert df["SMILES"].notna().all()
        assert df["PAMPA"].notna().all()

    train_ids = set(train["Structurally_Unique_ID"])
    val_ids = set(val["Structurally_Unique_ID"])

    assert train_ids.isdisjoint(val_ids)

    return train, val


def get_target_stats(train):
    """Calculate PAMPA normalization from training data only."""
    mean = float(train["PAMPA"].mean())
    std = float(train["PAMPA"].std(ddof=0))

    if std <= 0:
        raise ValueError("PAMPA standard deviation must be positive.")

    return mean, std


def make_graphs(df, mean, std):
    """Convert peptide records into labeled molecular graphs."""
    graphs = []

    for row in df.itertuples(index=False):
        graph = smiles_to_data(row.SMILES)

        graph.y = torch.tensor(
            [(row.PAMPA - mean) / std],
            dtype=torch.float32
        )

        graph.y_raw = torch.tensor(
            [row.PAMPA],
            dtype=torch.float32
        )

        graph.molecule_id = torch.tensor(
            [row.Structurally_Unique_ID],
            dtype=torch.long
        )

        graphs.append(graph)

    return graphs


def train_one_epoch(model, loader, optimizer, device):
    """Train the model for one epoch."""
    model.train()

    total_loss = 0
    total_molecules = 0

    for batch in loader:
        batch = batch.to(device)

        optimizer.zero_grad()

        predictions = model(batch)
        loss = torch.nn.functional.mse_loss(
            predictions, batch.y
        )

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * batch.num_graphs
        total_molecules += batch.num_graphs

    return total_loss / total_molecules


@torch.no_grad()
def validation_mae(model, loader, device, mean, std):
    """Calculate MAE in eval mode on the original PAMPA scale."""
    model.eval()

    total_error = 0
    total_molecules = 0

    for batch in loader:
        batch = batch.to(device)

        predictions = model(batch) * std + mean

        total_error += (
            predictions - batch.y_raw
        ).abs().sum().item()

        total_molecules += batch.num_graphs

    return total_error / total_molecules


def fit_model(
    model, train_loader, val_loader, optimizer,
    device, mean, std, max_epochs=100,
    patience=15, checkpoint_path=None,
    train_eval_loader=None
):
    """Train the model and monitor train/validation MAE."""

    # Use a non-shuffled loader for training-set evaluation.
    # Fallback preserves compatibility with older calls.
    if train_eval_loader is None:
        train_eval_loader = train_loader

    best_mae = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    history = []

    for epoch in range(1, max_epochs + 1):

        # Training step (model.train())
        train_loss = train_one_epoch(
            model, train_loader, optimizer, device
        )

        # Evaluate both splits using model.eval()
        train_mae = validation_mae(
            model, train_eval_loader, device, mean, std
        )

        val_mae = validation_mae(
            model, val_loader, device, mean, std
        )

        history.append({
            "epoch": epoch,
            "train_mse": train_loss,
            "train_mae": train_mae,
            "val_mae": val_mae
        })

        # Save the best validation model
        if val_mae < best_mae - 1e-4:
            best_mae = val_mae
            best_epoch = epoch
            epochs_without_improvement = 0

            if checkpoint_path is not None:
                torch.save({
                    "model_state_dict": model.state_dict(),
                    "target_mean": mean,
                    "target_std": std,
                    "best_epoch": epoch,
                    "val_mae": val_mae
                }, checkpoint_path)

        else:
            epochs_without_improvement += 1

        print(
            f"Epoch {epoch:03d} | "
            f"Train MSE: {train_loss:.4f} | "
            f"Train MAE: {train_mae:.4f} | "
            f"Val MAE: {val_mae:.4f}",
            flush=True
        )

        # Early stopping based only on validation MAE
        if epochs_without_improvement >= patience:
            print(f"\nEarly stopping at epoch {epoch}")
            break

    print(f"\nBest epoch: {best_epoch}")
    print(f"Best validation MAE: {best_mae:.4f}")

    return pd.DataFrame(history)


if __name__ == "__main__":
    train, val = load_experiment_a()

    print("Experiment A")
    print("Training records:", len(train))
    print("Validation records:", len(val))
    print("Unique training molecules:", train["Structurally_Unique_ID"].nunique())
    print("Unique validation molecules:", val["Structurally_Unique_ID"].nunique())
    print("Split validation: Passed")
