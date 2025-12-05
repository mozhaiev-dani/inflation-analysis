"""
Exploratory data analysis (EDA) utilities for the inflation-analysis project.

Responsibilities:
- Provide small, composable functions for summarizing the cleaned dataset.
- Stay independent of I/O (no file reading/writing here).
- Be reusable from scripts, tests, and notebooks.

Design notes:
- SRP: Only analytical summaries, no plotting or loading.
- ISP: Narrow, focused functions that are easy to compose.
- KISS: Simple groupby/aggregation logic.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import pandas as pd


@dataclass(frozen=True)
class EDAConfig:
    """
    Configuration for EDA summaries.

    Keeping column names configurable supports reuse and easier refactoring.
    """
    country_col: str = "name"
    decade_col: str = "decade"
    value_col: str = "avg_inflation"


DEFAULT_EDA_CONFIG: Final[EDAConfig] = EDAConfig()


class EDAError(RuntimeError):
    """
    Custom exception for EDA-related issues.

    Helps distinguish analytical errors (e.g. empty datasets, missing columns)
    from lower-level data loading or preprocessing errors.
    """


def _validate_df_for_eda(df: pd.DataFrame, cfg: EDAConfig) -> None:
    """
    Validate that the DataFrame is suitable for EDA.

    Raises:
    - EDAError if the DataFrame is empty or missing required columns.
    """
    if df is None:
        raise EDAError("Received None instead of a DataFrame for EDA.")

    if df.empty:
        raise EDAError("Received an empty DataFrame for EDA. Nothing to analyze.")

    required = {cfg.country_col, cfg.decade_col, cfg.value_col}
    missing = required.difference(df.columns)

    if missing:
        raise EDAError(
            f"DataFrame is missing required columns for EDA: {sorted(missing)}. "
            f"Available columns: {sorted(df.columns)}"
        )


def summarize_by_decade(
    df: pd.DataFrame,
    cfg: EDAConfig = DEFAULT_EDA_CONFIG,
) -> pd.DataFrame:
    """
    Compute summary statistics of inflation by decade.

    Returns a DataFrame with:
    - count, mean, median, std, min, max for each decade.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned inflation dataset.
    cfg : EDAConfig
        Configuration specifying column names.

    Raises
    ------
    EDAError
        If input data is empty or missing required columns.
    """
    _validate_df_for_eda(df, cfg)

    grouped = (
        df.groupby(cfg.decade_col)[cfg.value_col]
        .agg(["count", "mean", "median", "std", "min", "max"])
        .sort_index()
    )
    return grouped


def summarize_by_country(
    df: pd.DataFrame,
    cfg: EDAConfig = DEFAULT_EDA_CONFIG,
    sort_by: str = "mean",
    ascending: bool = False,
) -> pd.DataFrame:
    """
    Compute summary statistics of inflation by country across all decades.

    Returns a DataFrame with:
    - count, mean, median, std, min, max for each country.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned inflation dataset.
    cfg : EDAConfig
        Configuration specifying column names.
    sort_by : str
        Column to sort by (typically 'mean').
    ascending : bool
        Sort order.

    Raises
    ------
    EDAError
        If input data is empty or missing required columns.
    ValueError
        If sort_by is not one of the computed statistics.
    """
    _validate_df_for_eda(df, cfg)

    stats = (
        df.groupby(cfg.country_col)[cfg.value_col]
        .agg(["count", "mean", "median", "std", "min", "max"])
    )

    if sort_by not in stats.columns:
        raise ValueError(
            f"sort_by must be one of {list(stats.columns)}, got '{sort_by}'."
        )

    stats = stats.sort_values(by=sort_by, ascending=ascending)
    return stats


if __name__ == "__main__":
    # Quick manual verification: `python -m src.eda`
    from src.preprocessing import build_processed_dataset

    try:
        df_clean = build_processed_dataset()
        print("=== Summary by decade ===")
        print(summarize_by_decade(df_clean))
        print()
        print("=== Top 10 countries by mean inflation ===")
        print(summarize_by_country(df_clean).head(10))
    except EDAError as e:
        print("ERROR during EDA:")
        print(e)
