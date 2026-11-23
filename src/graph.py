
import numpy as np
from rdkit import Chem


# first we encode the atom feature categories

ELEMENTS = list(range(1, 119))
DEGREES = list(range(7))
CHARGES = [-2, -1, 0, 1, 2]
HYDROGENS = list(range(5))
HYBRIDIZATIONS = ["S", "SP", "SP2", "SP3", "SP3D", "SP3D2"]
CHIRALITIES = ["R", "S", "?", "none"]


def one_hot(value, categories):
    """One-hot encoding with an additional 'other' category."""
    return [int(value == x) for x in categories] + [
        int(value not in categories)
    ]


def atom_features(atom, chirality):
    """Encode the chemical properties of an atom."""
    return (
        one_hot(atom.GetAtomicNum(), ELEMENTS)
        + one_hot(atom.GetDegree(), DEGREES)
        + one_hot(atom.GetFormalCharge(), CHARGES)
        + one_hot(atom.GetTotalNumHs(), HYDROGENS)
        + one_hot(str(atom.GetHybridization()), HYBRIDIZATIONS)
        + [int(atom.GetIsAromatic()), int(atom.IsInRing())]
        + one_hot(chirality, CHIRALITIES)
    )


def get_atom_features(smiles):
    """Convert a SMILES string into an atom feature matrix."""
    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")

    centers = dict(Chem.FindMolChiralCenters(
        mol, includeUnassigned=True
    ))

    features = [
        atom_features(atom, centers.get(atom.GetIdx(), "none"))
        for atom in mol.GetAtoms()
    ]

    return np.array(features, dtype=np.float32)


# now we encode the bond feature categories


# Bond feature categories
BOND_TYPES = ["SINGLE", "DOUBLE", "TRIPLE", "AROMATIC"]

BOND_STEREOS = [
    "STEREONONE",
    "STEREOANY",
    "STEREOE",
    "STEREOZ",
    "STEREOCIS",
    "STEREOTRANS",
]

BOND_DIM = 14


def bond_features(bond):
    """Encode the chemical properties of a bond."""
    return (
        one_hot(str(bond.GetBondType()), BOND_TYPES)
        + [int(bond.GetIsConjugated())]
        + [int(bond.IsInRing())]
        + one_hot(str(bond.GetStereo()), BOND_STEREOS)
    )


def smiles_to_graph(smiles):
    """Convert a SMILES string into molecular graph arrays."""
    mol = Chem.MolFromSmiles(smiles)

    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError(f"Invalid or empty SMILES: {smiles}")

    # Atom features
    x = get_atom_features(smiles)

    # Bond connectivity and features
    edges = []
    edge_features = []

    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()

        features = bond_features(bond)

        # Both directions of each chemical bond
        edges.extend([[i, j], [j, i]])
        edge_features.extend([features, features])

    edge_index = np.array(
        edges, dtype=np.int64
    ).reshape(-1, 2).T

    edge_attr = np.array(
        edge_features, dtype=np.float32
    ).reshape(-1, BOND_DIM)

    return {
        "x": x,
        "edge_index": edge_index,
        "edge_attr": edge_attr,
    }



def smiles_to_data(smiles):
    """Convert SMILES into a PyTorch Geometric Data object."""
    import torch
    from torch_geometric.data import Data

    graph = smiles_to_graph(smiles)

    return Data(
        x=torch.tensor(graph["x"], dtype=torch.float32),
        edge_index=torch.tensor(graph["edge_index"].copy(), dtype=torch.long),
        edge_attr=torch.tensor(graph["edge_attr"], dtype=torch.float32),
    )
