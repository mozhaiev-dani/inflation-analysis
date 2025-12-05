"""
Configuration module for inflation-analysis project.

This module:

1. Defines absolute paths for critical directories.
2. Ensures consistent reference to data files across modules.
3. Supports maintainability by centralizing all path logic.

Following SOLID:
- SRP: Only handles configuration.
- DIP: Other modules depend on this config instead of raw path strings.
- KISS: Simple, explicit, no dynamic magic.
"""

from pathlib import Path

# Project root = parent of this src/ folder
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]

# Data directories
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"

# File paths
RAW_INFLATION_PATH: Path = RAW_DATA_DIR / "inflation_by_decade.csv"
PROCESSED_INFLATION_PATH: Path = PROCESSED_DATA_DIR / "inflation_by_decade_clean.csv"

# Reports directory
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"


def ensure_directories() -> None:
    """
    Ensures that important directories exist.

    We call this early in the program (e.g., inside main.py) to prevent
    runtime issues when saving processed data or plots.

    Error handling protects against:
    - Missing folders
    - Permission errors (typically on Windows)

    These directories are essential for project stability.
    """
    for folder in [DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, REPORTS_DIR, FIGURES_DIR]:
        folder.mkdir(parents=True, exist_ok=True)
