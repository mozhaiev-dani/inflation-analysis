"""
Data loading utilities for the inflation-analysis project.

Responsibilities:
- Provide a single, well-defined function to load the raw inflation dataset.
- Hide CSV reading details (delimiter, encoding) from the rest of the code.
- Perform basic sanity checks and raise clear errors when loading fails.

Design notes:
- SRP: Only handles data loading, no cleaning or analysis.
- DIP: Other modules depend on this interface, not on pandas.read_csv specifics.
- KISS: Simple functional API, no unnecessary abstraction.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

from src.config import RAW_INFLATION_PATH


class DataLoadError(RuntimeError):
    """
    Custom exception type for data loading issues.

    This allows callers to distinguish data loading problems
    from other runtime errors and handle them accordingly.
    """


def load_raw_inflation(path: Optional[Path] = None) -> pd.DataFrame:
    """
    Load the raw inflation dataset as a pandas DataFrame.

    Parameters
    ----------
    path : Optional[Path]
        Optional override path to the CSV file. If None, uses RAW_INFLATION_PATH
        from the central configuration.

    Returns
    -------
    pd.DataFrame
        Raw inflation data exactly as stored in the CSV file.

    Raises
    ------
    DataLoadError
        If the file cannot be found, decoded, or parsed.
    """
    csv_path = path or RAW_INFLATION_PATH

    try:
        # Common patterns for European-style CSV:
        # - Semicolon separator
        # - Comma as decimal separator (handled later in preprocessing)
        # - Possible Windows-1251 / UTF-8 encoding issues
        df = pd.read_csv(
            csv_path,
            sep=";",           # adjust here if your file uses another delimiter
            encoding="utf-8",  # if this fails, we fall back below
        )
        return df

    except UnicodeDecodeError:
        # Retry with a Windows-friendly encoding; common when data comes from Excel.
        try:
            df = pd.read_csv(
                csv_path,
                sep=";",
                encoding="cp1251",  # typical legacy Windows encoding for Cyrillic locales
            )
            return df
        except Exception as exc:  # noqa: BLE001
            raise DataLoadError(
                f"Failed to decode CSV file at '{csv_path}'. "
                "Tried encodings: utf-8, cp1251."
            ) from exc

    except FileNotFoundError as exc:
        raise DataLoadError(
            f"Raw inflation CSV file not found at '{csv_path}'. "
            "Ensure the file exists and the path in config.RAW_INFLATION_PATH is correct."
        ) from exc

    except pd.errors.ParserError as exc:
        raise DataLoadError(
            f"Failed to parse CSV file at '{csv_path}'. "
            "Check delimiter (sep), header row, and overall file structure."
        ) from exc

    except Exception as exc:  # noqa: BLE001
        # Defensive catch-all to keep the failure explicit.
        raise DataLoadError(
            f"Unexpected error while loading CSV file at '{csv_path}': {exc}"
        ) from exc


if __name__ == "__main__":
    # Allow quick manual verification: `python -m src.data_loader` from project root.
    from src.config import ensure_directories

    ensure_directories()

    try:
        df_preview = load_raw_inflation()
        print("Loaded raw inflation dataset successfully.")
        print("Shape:", df_preview.shape)
        print(df_preview.head())
    except DataLoadError as e:
        print("ERROR while loading dataset:")
        print(e)
