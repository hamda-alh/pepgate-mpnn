import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors


DESCRIPTOR_NAMES = [
    "MolWt",
    "TPSA",
    "MolLogP",
    "NumHDonors",
    "NumHAcceptors",
    "NumRotatableBonds",
    "FractionCSP3"
]


def get_descriptors(smiles):
    """Calculate physicochemical descriptors from SMILES."""
    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")

    values = [
        Descriptors.MolWt(mol),
        Descriptors.TPSA(mol),
        Descriptors.MolLogP(mol),
        Descriptors.NumHDonors(mol),
        Descriptors.NumHAcceptors(mol),
        Descriptors.NumRotatableBonds(mol),
        Descriptors.FractionCSP3(mol)
    ]

    return np.array(values, dtype=np.float32)


from rdkit.Chem import rdFingerprintGenerator


morgan_generator = rdFingerprintGenerator.GetMorganGenerator(
    radius=2,
    fpSize=2048,
    includeChirality=True
)


def get_fingerprint(smiles):
    """Calculate a chirality-aware Morgan fingerprint."""
    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")

    return morgan_generator.GetFingerprintAsNumPy(mol).astype(np.float32)


def smiles_to_feature_data(
    smiles, use_descriptors=False, use_fingerprints=False, scaler=None
):
    """Create a molecular graph with optional molecular features."""
    import torch
    from graph import smiles_to_data

    data = smiles_to_data(smiles)

    if use_descriptors:
        if scaler is None:
            raise ValueError("A fitted descriptor scaler is required.")

        desc = get_descriptors(smiles).reshape(1, -1)
        desc = scaler.transform(desc)
        data.descriptors = torch.tensor(desc, dtype=torch.float32)

    if use_fingerprints:
        fp = get_fingerprint(smiles).reshape(1, -1)
        data.fingerprint = torch.tensor(fp, dtype=torch.float32)

    return data
