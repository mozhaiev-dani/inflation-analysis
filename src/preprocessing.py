"""
Preprocessing utilities for the inflation-analysis project.

Responsibilities:
- Transform the raw inflation dataset into a clean, analysis-ready DataFrame.
- Handle locale-specific numeric formats (comma as decimal separator).
- Enforce consistent data types and basic validation.
- Provide a single entrypoint to build and persist the processed dataset.

Design notes:
- SRP: Only handles data cleaning and saving of processed data.
- DIP: Depends on config and data_loader abstractions instead of hardcoded paths.
- KISS: Straightforward functional pipeline, no over-engineering.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import pandas as pd

from src.config import (
    PROCESSED_DATA_DIR,
    PROCESSED_INFLATION_PATH,
    ensure_directories,
)
from src.data_loader import load_raw_inflation, DataLoadError


@dataclass(frozen=True)
class PreprocessingConfig:
    """
    Configuration for preprocessing.

    Using a dataclass keeps parameters explicit and easily extendable,
    without introducing tight coupling or global state.
    """
    decimal_comma_columns: tuple[str, ...] = ("avg_inflation",)
    country_col: str = "name"
    decade_col: str = "decade"


# Single, immutable config instance for this dataset.
DEFAULT_CONFIG: Final[PreprocessingConfig] = PreprocessingConfig()


class PreprocessingError(RuntimeError):
    """
    Custom exception for preprocessing-specific issues.

    This makes it easy to distinguish preprocessing errors from
    data loading or other runtime failures.
    """


def _to_float_from_comma(value: object) -> float:
    """
    Convert strings like '529,47' to float 529.47.

    Handles:
    - None / NaN -> NaN
    - Numeric values passed through unchanged
    - Strips spaces and non-breaking spaces

    Raises:
    - ValueError if conversion fails, which is then handled by caller.
    """
    if pd.isna(value):
        return float("nan")

    if isinstance(value, (int, float)):
        return float(value)

    s = str(value).strip().replace(" ", "").replace("\u00a0", "")
    s = s.replace(",", ".")

    return float(s)


def _normalize_columns(df: pd.DataFrame, cfg: PreprocessingConfig) -> pd.DataFrame:
    """
    Normalize and validate column names.

    - Lowercases and strips whitespace.
    - Verifies required columns exist.
    """
    df = df.copy()
    df.columns = [c.strip().lower() for c in df.columns]

    required = {cfg.country_col, cfg.decade_col, *cfg.decimal_comma_columns}
    missing = required.difference(df.columns)

    if missing:
        raise PreprocessingError(
            f"Missing required columns in raw dataset: {sorted(missing)}. "
            f"Available columns: {sorted(df.columns)}"
        )

    return df


def _convert_decimal_columns(df: pd.DataFrame, cfg: PreprocessingConfig) -> pd.DataFrame:
    """
    Convert specified comma-decimal columns to float dtype.
    """
    df = df.copy()

    for col in cfg.decimal_comma_columns:
        try:
            df[col] = df[col].apply(_to_float_from_comma)
        except ValueError as exc:
            raise PreprocessingError(
                f"Failed to convert values in column '{col}' to float. "
                "Check for unexpected non-numeric values."
            ) from exc

    return df


def _enforce_types(df: pd.DataFrame, cfg: PreprocessingConfig) -> pd.DataFrame:
    """
    Enforce final data types and basic cleaning.

    - Country and decade as categorical
    - Strip whitespace from string-like columns
    """
    df = df.copy()

    df[cfg.country_col] = df[cfg.country_col].astype(str).str.strip()
    df[cfg.decade_col] = df[cfg.decade_col].astype(str).str.strip()

    df[cfg.country_col] = df[cfg.country_col].astype("category")
    df[cfg.decade_col] = df[cfg.decade_col].astype("category")

    return df


def clean_inflation(
    cfg: PreprocessingConfig = DEFAULT_CONFIG,
) -> pd.DataFrame:
    """
    Load and clean the raw inflation dataset.

    Steps:
    1. Load raw data via data_loader.
    2. Normalize and validate columns.
    3. Convert locale-specific numeric formats to floats.
    4. Enforce final dtypes.

    Returns
    -------
    pd.DataFrame
        Cleaned inflation dataset.

    Raises
    ------
    DataLoadError
        If the underlying data cannot be loaded.
    PreprocessingError
        If validation or conversions fail.
    """
    try:
        raw_df = load_raw_inflation()
    except DataLoadError:
        # Propagate with the same type; caller decides how to log/handle it.
        raise

    df = _normalize_columns(raw_df, cfg)
    df = _convert_decimal_columns(df, cfg)
    df = _enforce_types(df, cfg)

    return df


def save_processed(df: pd.DataFrame) -> None:
    """
    Save cleaned DataFrame to the processed dataset path.

    Ensures the target directory exists beforehand.
    """
    ensure_directories()
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_INFLATION_PATH, index=False)


def build_processed_dataset(
    cfg: PreprocessingConfig = DEFAULT_CONFIG,
) -> pd.DataFrame:
    """
    Full preprocessing pipeline for the inflation dataset.

    - Loads raw data
    - Cleans and normalizes it
    - Persists the processed CSV
    - Returns the cleaned DataFrame for further use

    This is the main entrypoint other modules (main.py, notebooks, tests)
    should call.
    """
    df_clean = clean_inflation(cfg)
    save_processed(df_clean)
    return df_clean


if __name__ == "__main__":
    # Quick manual verification: `python -m src.preprocessing`
    try:
        ensure_directories()
        df_clean = build_processed_dataset()
        print("Processed dataset built successfully.")
        print("Shape:", df_clean.shape)
        print(df_clean.head())
    except (DataLoadError, PreprocessingError) as e:
        print("ERROR during preprocessing:")
        print(e)
