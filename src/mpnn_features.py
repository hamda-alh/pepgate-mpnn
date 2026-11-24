import torch
from torch import nn
from torch_geometric.nn import global_add_pool

from model import MolecularMPNN


class FeatureMPNN(MolecularMPNN):
    """GINE model with optional molecular features."""

    def __init__(self, use_descriptors=False, use_fingerprints=False):
        super().__init__()

        self.use_descriptors = use_descriptors
        self.use_fingerprints = use_fingerprints

        input_dim = 128

        # Optional physicochemical descriptors
        if use_descriptors:
            self.descriptor_encoder = nn.Sequential(
                nn.Linear(7, 16),
                nn.ReLU()
            )
            input_dim += 16

        # Optional Morgan fingerprints
        if use_fingerprints:
            self.fingerprint_encoder = nn.Sequential(
                nn.Linear(2048, 64),
                nn.ReLU()
            )
            input_dim += 64

        # Predict PAMPA from combined molecular features
        self.regressor = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, data):

        # Encode atoms
        x = self.atom_encoder(data.x)

        # GINE message passing
        for conv in self.convs:
            x = conv(x, data.edge_index, data.edge_attr)
            x = torch.relu(x)
            x = self.dropout(x)

        # Molecular graph embedding
        batch = getattr(data, "batch", None)

        if batch is None:
            batch = torch.zeros(
                x.size(0), dtype=torch.long, device=x.device
            )

        graph_embedding = global_add_pool(x, batch)

        # Combine graph embedding with optional features
        features = [graph_embedding]

        if self.use_descriptors:
            desc = self.descriptor_encoder(data.descriptors)
            features.append(desc)

        if self.use_fingerprints:
            fp = self.fingerprint_encoder(data.fingerprint)
            features.append(fp)

        combined = torch.cat(features, dim=1)

        return self.regressor(combined).squeeze(-1)
