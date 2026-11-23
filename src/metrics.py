
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(y_true, y_pred):
    """Evaluate PAMPA prediction accuracy."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "R2": r2_score(y_true, y_pred),
        "Spearman": (
            spearmanr(y_true, y_pred).statistic
            if np.unique(y_true).size > 1 and np.unique(y_pred).size > 1
            else np.nan
        )
    }


def evaluate_pools(data):
    """Evaluate candidate selection for each parent peptide."""
    if data.empty:
        raise ValueError("No candidate pools to evaluate.")

    data = data.reset_index(drop=True)

    columns = ["parent_pampa", "candidate_pampa", "predicted_pampa"]
    if data[columns].isna().any().any():
        raise ValueError("Missing PAMPA values or predictions.")

    keys = ["source", "parent_structure_id"]
    if "split" in data.columns:
        keys = ["split"] + keys

    results = []

    for _, group in data.groupby(keys):
        assert group["candidate_structure_id"].is_unique

        parent = group["parent_pampa"].iloc[0]
        changes = group["candidate_pampa"] - parent

        chosen = group.loc[group["predicted_pampa"].idxmax()]

        forced = chosen["candidate_pampa"] - parent
        oracle = changes.max()
        edit = chosen["predicted_pampa"] > parent
        optional = forced if edit else 0.0
        n = len(group)

        row = {
            "source": group["source"].iloc[0],
            "parent_structure_id": group["parent_structure_id"].iloc[0],
            "selected_candidate_id": chosen["candidate_structure_id"],
            "n_candidates": n,
            "edit": bool(edit),

            # Model decisions
            "forced_improvement": forced,
            "optional_improvement": optional,
            "best_candidate": np.isclose(forced, oracle, atol=1e-8, rtol=0),
            "missed_opportunity": not edit and oracle > 0,

            # Oracle
            "oracle_forced": oracle,
            "oracle_optional": max(0, oracle),
            "forced_regret": oracle - forced,
            "optional_regret": max(0, oracle) - optional,

            # Random selection
            "random_forced": changes.mean(),
            "random_optional": changes.sum() / (n + 1),
            "random_forced_success": (changes > 0).mean(),
            "random_forced_worsen": (changes < 0).mean(),
            "random_optional_success": (changes > 0).sum() / (n + 1),
            "random_optional_worsen": (changes < 0).sum() / (n + 1)
        }

        if "split" in group.columns:
            row["split"] = group["split"].iloc[0]

        if "family_key" in group.columns:
            row["family_key"] = group["family_key"].iloc[0]

        results.append(row)

    return pd.DataFrame(results)


def optimization_metrics(pools):
    """Summarize peptide optimization performance."""
    forced = pools["forced_improvement"]
    optional = pools["optional_improvement"]
    edited = optional[pools["edit"]]

    return pd.Series({
        "Number of pools": len(pools),

        # Forced-edit evaluation
        "Forced mean improvement": forced.mean(),
        "Forced random improvement": pools["random_forced"].mean(),
        "Forced advantage over random": (
            forced - pools["random_forced"]
        ).mean(),
        "Forced improvement rate (%)": 100 * (forced > 0).mean(),
        "Forced worsening rate (%)": 100 * (forced < 0).mean(),
        "Random forced improvement rate (%)":
            100 * pools["random_forced_success"].mean(),
        "Best candidate selected (%)":
            100 * pools["best_candidate"].mean(),
        "Forced mean regret": pools["forced_regret"].mean(),

        # Edit-or-keep evaluation
        "Optional mean improvement": optional.mean(),
        "Optional random improvement": pools["random_optional"].mean(),
        "Optional advantage over random": (
            optional - pools["random_optional"]
        ).mean(),
        "Optional oracle improvement": pools["oracle_optional"].mean(),
        "Optional mean regret": pools["optional_regret"].mean(),
        "Optional improvement rate (%)": 100 * (optional > 0).mean(),
        "Optional worsening rate (%)": 100 * (optional < 0).mean(),
        "Optional no-change rate (%)": 100 * (optional == 0).mean(),

        # Random baseline
        "Random optional improvement rate (%)":
            100 * pools["random_optional_success"].mean(),
        "Random optional worsening rate (%)":
            100 * pools["random_optional_worsen"].mean(),

        # Model decision behavior
        "Edit rate (%)": 100 * pools["edit"].mean(),
        "Success when edited (%)":
            100 * (edited > 0).mean() if len(edited) else np.nan,
        "Missed opportunities": pools["missed_opportunity"].sum()
    })
