"""
Plotting utilities for the inflation-analysis project.

Responsibilities:
- Generate reusable visualizations from cleaned inflation data.
- Save plots into the reports/figures directory for portfolio usage.
- Remain independent of data loading and preprocessing details.

Design notes:
- SRP: Only handles plotting, no data cleaning or loading.
- DIP: Depends on generic DataFrame inputs and config paths.
- KISS: Simple, explicit plotting functions using matplotlib/seaborn.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import FIGURES_DIR, ensure_directories
from src.eda import EDAConfig, EDAError, summarize_by_decade, summarize_by_country


def _ensure_figures_dir() -> None:
    """
    Ensure that the figures directory exists.

    This protects against FileNotFoundError when saving plots.
    """
    ensure_directories()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def plot_decade_boxplot(
    df: pd.DataFrame,
    cfg: EDAConfig = EDAConfig(),
    output_path: Optional[Path] = None,
) -> Path:
    """
    Create a boxplot of inflation distribution by decade.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned inflation dataset.
    cfg : EDAConfig
        Configuration specifying column names.
    output_path : Optional[Path]
        Optional custom path for saving the plot. If None, uses a default
        filename under FIGURES_DIR.

    Returns
    -------
    Path
        Path to the saved PNG file.

    Raises
    ------
    EDAError
        If the input DataFrame is invalid for EDA.
    """
    _ensure_figures_dir()

    if output_path is None:
        output_path = FIGURES_DIR / "inflation_boxplot_by_decade.png"

    # Validation via EDA summaries (reuses existing logic)
    _ = summarize_by_decade(df, cfg)

    plt.close("all")  # defensive: clear any existing figures
    fig, ax = plt.subplots(figsize=(8, 5))

    sns.boxplot(
        data=df,
        x=cfg.decade_col,
        y=cfg.value_col,
        ax=ax,
    )

    ax.set_title("Inflation Distribution by Decade")
    ax.set_xlabel("Decade")
    ax.set_ylabel("Average annual inflation (%)")

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)

    return output_path


def plot_top_countries_trend(
    df: pd.DataFrame,
    cfg: EDAConfig = EDAConfig(),
    top_n: int = 10,
    output_path: Optional[Path] = None,
) -> Path:
    """
    Plot inflation trends by decade for the top N countries by mean inflation.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned inflation dataset.
    cfg : EDAConfig
        Configuration specifying column names.
    top_n : int
        Number of countries with highest mean inflation to include.
    output_path : Optional[Path]
        Optional custom path for saving the plot. If None, uses a default
        filename under FIGURES_DIR.

    Returns
    -------
    Path
        Path to the saved PNG file.

    Raises
    ------
    EDAError
        If the input DataFrame is invalid for EDA.
    """
    _ensure_figures_dir()

    if output_path is None:
        output_path = FIGURES_DIR / "inflation_trend_top_countries.png"

    # Use EDA summary to select top countries by mean inflation
    stats = summarize_by_country(df, cfg=cfg, sort_by="mean", ascending=False)
    top_countries = stats.head(top_n).index

    df_top = df[df[cfg.country_col].isin(top_countries)].copy()

    # Attempt to enforce natural decade ordering if recognizable
    decade_order = ["1990s", "2000s", "2010s", "2020s"]
    if set(decade_order).issuperset(set(df_top[cfg.decade_col].unique())):
        df_top[cfg.decade_col] = pd.Categorical(
            df_top[cfg.decade_col],
            categories=decade_order,
            ordered=True,
        )

    plt.close("all")
    fig, ax = plt.subplots(figsize=(9, 5))

    sns.lineplot(
        data=df_top,
        x=cfg.decade_col,
        y=cfg.value_col,
        hue=cfg.country_col,
        marker="o",
        ax=ax,
    )

    ax.set_title(f"Inflation Trend by Decade – Top {top_n} Countries")
    ax.set_xlabel("Decade")
    ax.set_ylabel("Average annual inflation (%)")
    ax.legend(title="Country", bbox_to_anchor=(1.05, 1), loc="upper left")

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)

    return output_path


if __name__ == "__main__":
    # Quick manual verification: `python -m src.plots`
    from src.preprocessing import build_processed_dataset

    try:
        df_clean = build_processed_dataset()

        boxplot_path = plot_decade_boxplot(df_clean)
        print(f"Saved boxplot to: {boxplot_path}")

        trend_path = plot_top_countries_trend(df_clean, top_n=8)
        print(f"Saved trend plot to: {trend_path}")
    except EDAError as e:
        print("ERROR during plotting (EDA-level issue):")
        print(e)
    except Exception as e:  # noqa: BLE001
        print("Unexpected error during plotting:")
        print(e)
