from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed"


def load_experiment_a():
    """Load the frozen training and validation data for Experiment A."""

    peptides = pd.read_csv(DATA_DIR / "peptides.csv")
    splits = pd.read_csv(DATA_DIR / "identity_split_v1.csv")

    # Assign each molecule to its original split
    data = peptides.merge(
        splits,
        on="Structurally_Unique_ID",
        how="left",
        validate="many_to_one"
    )

    assert data["split"].notna().all()

    # Keep only training and validation records
    train = data[data["split"] == "train"].copy()
    val = data[data["split"] == "val"].copy()

    # Check labels and molecular structures
    for df in [train, val]:
        assert df["SMILES"].notna().all()
        assert df["PAMPA"].notna().all()

    # Ensure no molecular identity appears in both sets
    train_ids = set(train["Structurally_Unique_ID"])
    val_ids = set(val["Structurally_Unique_ID"])

    assert train_ids.isdisjoint(val_ids)

    return train, val


if __name__ == "__main__":
    train, val = load_experiment_a()

    print("Experiment A")
    print("Training records:", len(train))
    print("Validation records:", len(val))
    print("Unique training molecules:", train["Structurally_Unique_ID"].nunique())
    print("Unique validation molecules:", val["Structurally_Unique_ID"].nunique())
    print("Split validation: Passed")


import torch
from graph import smiles_to_data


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

        # Normalized target used during training
        graph.y = torch.tensor(
            [(row.PAMPA - mean) / std],
            dtype=torch.float32
        )

        # Original target used for evaluation
        graph.y_raw = torch.tensor(
            [row.PAMPA],
            dtype=torch.float32
        )

        # Keep the identity for matching predictions later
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
        loss = torch.nn.functional.mse_loss(predictions, batch.y)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * batch.num_graphs
        total_molecules += batch.num_graphs

    return total_loss / total_molecules


@torch.no_grad()
def validation_mae(model, loader, device, mean, std):
    """Calculate validation MAE in original PAMPA units."""
    model.eval()

    total_error = 0
    total_molecules = 0

    for batch in loader:
        batch = batch.to(device)

        # Convert predictions back to original PAMPA values
        predictions = model(batch) * std + mean

        total_error += (
            predictions - batch.y_raw
        ).abs().sum().item()

        total_molecules += batch.num_graphs

    return total_error / total_molecules
