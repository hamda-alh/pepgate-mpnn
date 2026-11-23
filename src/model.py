import torch
from torch import nn
from torch_geometric.nn import GINEConv, global_add_pool


class MolecularMPNN(nn.Module):
    """GINE model for molecular permeability prediction."""

    def __init__(self, hidden_dim=128, num_layers=3, dropout=0.1):
        super().__init__()

        # Convert atom features into learned embeddings
        self.atom_encoder = nn.Linear(153, hidden_dim)

        # Message-passing layers
        self.convs = nn.ModuleList()

        for _ in range(num_layers):
            mlp = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim)
            )

            self.convs.append(GINEConv(mlp, edge_dim=14))

        self.dropout = nn.Dropout(dropout)

        # Predict one value for each molecule
        self.regressor = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, data):
        x = self.atom_encoder(data.x)

        # Update atom embeddings using bonds and neighbors
        for conv in self.convs:
            x = conv(x, data.edge_index, data.edge_attr)
            x = torch.relu(x)
            x = self.dropout(x)

        # Combine atom embeddings into molecular embeddings
        batch = getattr(data, "batch", None)

        if batch is None:
            batch = torch.zeros(
                x.size(0), dtype=torch.long, device=x.device
            )

        x = global_add_pool(x, batch)

        # One prediction per molecule
        return self.regressor(x).squeeze(-1)
