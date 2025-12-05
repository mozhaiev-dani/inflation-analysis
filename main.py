"""
Main entrypoint for the inflation-analysis project.

This script:

1. Ensures required directories exist.
2. Builds the processed inflation dataset from raw CSV data.
3. Computes descriptive summaries (by decade, by country).
4. Generates key plots and saves them to the reports/figures directory.

Usage (from project root):
    python main.py

Design notes:
- SRP: This module orchestrates the high-level workflow; it does not implement
  low-level logic (loading, cleaning, plotting).
- DIP: Depends on abstractions provided by src modules (config, preprocessing,
  EDA, plotting) rather than on concrete implementations like pandas.read_csv.
- KISS: Linear, readable flow suitable for a portfolio project.
"""

from __future__ import annotations

from textwrap import indent

from src.config import ensure_directories
from src.preprocessing import build_processed_dataset, PreprocessingError
from src.eda import summarize_by_decade, summarize_by_country, EDAError
from src.plots import plot_decade_boxplot, plot_top_countries_trend
from src.data_loader import DataLoadError


def main() -> None:
    """
    Run the full analysis pipeline:

    1. Ensure directories.
    2. Build processed dataset.
    3. Print key summaries.
    4. Generate and save plots.

    All errors are handled with clear messages, suitable for CLI usage.
    """
    print("=== Inflation Analysis Pipeline ===")

    # 1) Ensure directory structure is in place
    print("[1/4] Ensuring directory structure...")
    ensure_directories()
    print("      Directories OK.")

    # 2) Build processed dataset
    print("[2/4] Building processed dataset from raw CSV...")
    try:
        df_clean = build_processed_dataset()
    except DataLoadError as exc:
        print("ERROR: Failed to load raw dataset.")
        print(f"Details: {exc}")
        return
    except PreprocessingError as exc:
        print("ERROR: Failed during preprocessing.")
        print(f"Details: {exc}")
        return

    print(f"      Processed dataset shape: {df_clean.shape}")

    # 3) Compute and print summaries
    print("[3/4] Computing descriptive summaries...")

    try:
        by_decade = summarize_by_decade(df_clean)
        by_country = summarize_by_country(df_clean)
    except EDAError as exc:
        print("ERROR: Failed during EDA.")
        print(f"Details: {exc}")
        return

    print("\n--- Summary by decade ---")
    print(indent(by_decade.to_string(), prefix="  "))

    print("\n--- Top 10 countries by mean inflation ---")
    print(indent(by_country.head(10).to_string(), prefix="  "))

    # 4) Generate plots
    print("\n[4/4] Generating plots...")

    try:
        boxplot_path = plot_decade_boxplot(df_clean)
        trend_path = plot_top_countries_trend(df_clean, top_n=8)
    except EDAError as exc:
        print("ERROR: Failed during plotting due to invalid data.")
        print(f"Details: {exc}")
        return
    except Exception as exc:  # noqa: BLE001
        print("ERROR: Unexpected error during plotting.")
        print(f"Details: {exc}")
        return

    print(f"      Saved boxplot to: {boxplot_path}")
    print(f"      Saved trend plot to: {trend_path}")

    print("\n=== Pipeline finished successfully. ===")


if __name__ == "__main__":
    main()
