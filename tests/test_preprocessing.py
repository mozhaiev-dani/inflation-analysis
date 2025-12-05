"""
Tests for src.preprocessing module.

Focus:
- Comma-decimal to float conversion.
- Basic cleaning behavior.
- Proper error handling on malformed data.

These tests help catch regressions when the preprocessing logic evolves.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.preprocessing import (
    PreprocessingConfig,
    PreprocessingError,
    clean_inflation,
    _to_float_from_comma,         # internal helper, tested explicitly
    _normalize_columns,           # internal helper
    _convert_decimal_columns,     # internal helper
)
from src.data_loader import load_raw_inflation


def test_to_float_from_comma_basic_cases() -> None:
    """
    _to_float_from_comma should handle typical numeric formats robustly.
    """
    assert _to_float_from_comma("1,23") == pytest.approx(1.23)
    assert _to_float_from_comma("529,47") == pytest.approx(529.47)
    assert _to_float_from_comma("  10,0  ") == pytest.approx(10.0)
    assert _to_float_from_comma(5) == pytest.approx(5.0)
    assert _to_float_from_comma(5.5) == pytest.approx(5.5)
    assert str(_to_float_from_comma(None)) == str(float("nan"))


def test_normalize_columns_missing_required_column_raises() -> None:
    """
    _normalize_columns should fail fast when required columns are missing.
    """
    cfg = PreprocessingConfig(
        decimal_comma_columns=("avg_inflation",),
        country_col="name",
        decade_col="decade",
    )

    df = pd.DataFrame(
        {
            "name": ["CountryA"],
            # 'decade' is intentionally missing
            "avg_inflation": ["10,0"],
        }
    )

    with pytest.raises(PreprocessingError):
        _normalize_columns(df, cfg)


def test_convert_decimal_columns_invalid_value_raises() -> None:
    """
    _convert_decimal_columns should raise PreprocessingError on non-numeric garbage.
    """
    cfg = PreprocessingConfig(decimal_comma_columns=("avg_inflation",))

    df = pd.DataFrame(
        {
            "name": ["CountryA"],
            "decade": ["1990s"],
            "avg_inflation": ["not_a_number"],
        }
    )

    df_norm = _normalize_columns(df, cfg)

    with pytest.raises(PreprocessingError):
        _convert_decimal_columns(df_norm, cfg)


def test_clean_inflation_integration_basic_shape_and_types() -> None:
    """
    clean_inflation should return a non-empty DataFrame with expected dtypes
    when the underlying raw dataset is valid.
    """
    # This uses the real loader and real raw CSV file.
    raw_df = load_raw_inflation()
    assert not raw_df.empty, "Raw dataset should not be empty for this test."

    df_clean = clean_inflation()

    # Basic expectations: non-empty, contains key columns, correct dtypes
    assert not df_clean.empty
    assert {"name", "decade", "avg_inflation"}.issubset(df_clean.columns)

    assert df_clean["name"].dtype.name == "category"
    assert df_clean["decade"].dtype.name == "category"
    assert df_clean["avg_inflation"].dtype == float
