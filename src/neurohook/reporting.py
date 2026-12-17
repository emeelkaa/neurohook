"""Tables and figures for the results."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd

CHANCE_LABEL = "Chance level"


def results_table(results: Mapping[str, np.ndarray]) -> pd.DataFrame:
    """Builds one row per model with the mean and spread of its rho."""
    return pd.DataFrame(
        {"model": name, "rho_mean": scores.mean(), "rho_std": scores.std()}
        for name, scores in results.items()
    ).set_index("model")


def plot_results(
    results: Mapping[str, np.ndarray],
    n_videos: int,
    save_to: str | Path | None = None,
):
    """Draws a horizontal bar chart of each model's rho, with error bars."""
    import matplotlib.pyplot as plt

    table = results_table(results)
    palette = ["#999999", "#44aa77", "#cc5555", "#3366cc", "#aa66cc"]
    colors = [
        "#dddddd" if name == CHANCE_LABEL else palette[i % len(palette)]
        for i, name in enumerate(table.index)
    ]

    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.barh(table.index, table.rho_mean, xerr=table.rho_std, color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Spearman rho with ECR (higher = better prediction)")
    ax.set_title(f"Predicting the hook (ECR) of {n_videos} Snapchat videos")
    ax.invert_yaxis()
    fig.tight_layout()
    if save_to is not None:
        fig.savefig(save_to, dpi=150)
    return fig
