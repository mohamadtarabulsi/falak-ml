# SPDX-License-Identifier: SUL-1.0
"""Read numeric panel columns without accepting precision loss."""

import decimal

import numpy as np
import pandas as pd


def _check_precision(values: pd.Series, parsed: pd.Series) -> None:
    """Rejects underflow and integer rounding near the binary64 limit."""
    # Above 2**53 consecutive integers can map to the same float. Check the
    # boundary too, since 2**53 + 1 rounds down to 2**53.
    check = parsed.abs().ge(2**53)
    if not pd.api.types.is_integer_dtype(values.dtype):
        # A tiny decimal can underflow to zero, but a typed integer cannot.
        check |= parsed.eq(0)
    for raw, number in zip(values[check], parsed[check], strict=True):
        if isinstance(raw, str):
            try:
                raw = decimal.Decimal(raw)
            except decimal.InvalidOperation as error:
                raise ValueError(f"{values.name} out of range") from error
        elif isinstance(raw, np.integer):
            raw = int(raw)
        if raw != number:
            raise ValueError(f"{values.name} loses precision as float64")


def _is_number(value: object) -> bool:
    """Tells whether one cell holds a finite real number."""
    if isinstance(value, (bool, np.bool_)):
        return False
    try:
        return bool(np.isfinite(float(value)))
    except (TypeError, ValueError, OverflowError):
        return False


def _refusal(values: pd.Series) -> ValueError:
    """Shows the first cell that is no number, or counts the blank ones."""
    text = f"{values.name} requires finite numeric values"
    filled = values[values.notna()]
    odd = next((cell for cell in filled if not _is_number(cell)), None)
    if odd is not None:
        text += f", not {odd!r}"
        if values.name == "y" and isinstance(odd, str):
            text += ". forecast.clean_data reads numbers from text"
    elif values.name != "y" and len(filled) < len(values):
        text += (
            f", but {len(values) - len(filled)} of {len(values)} rows are "
            "blank. Fill them in, or see docs/regression.md"
            "#fill-blanks-and-encode-labels-in-each-fold"
        )
    return ValueError(text)


def _flags(values: pd.Series) -> pd.Series:
    """Counts a yes or no input, such as an open store, as 1 or 0."""
    if values.name == "y" or not pd.api.types.is_bool_dtype(values.dtype):
        return values
    return values.astype(float if values.dtype == bool else "Float64")


def numeric_column(values: pd.Series) -> pd.Series:
    """Reads finite real numbers and permits blank targets for future rows."""
    values = _flags(values)
    if values.dtype == np.dtype(float):
        valid = np.isfinite(values.to_numpy())
        if values.name == "y":
            valid |= np.isnan(values.to_numpy())
        if not valid.all():
            raise _refusal(values)
        return values
    values = values.mask(values.eq(""))
    if pd.api.types.infer_dtype(values) not in {
        "integer",
        "floating",
        "decimal",
        "mixed-integer-float",
        "string",
        "empty",
    }:
        raise _refusal(values)
    try:
        # Direct conversion preserves small decimals in fixed-point notation.
        numbers = values.to_numpy(dtype=float, na_value=np.nan)
        parsed = pd.Series(numbers, index=values.index, name=values.name)
    except (TypeError, ValueError, OverflowError) as error:
        raise _refusal(values) from error
    allowed = values.isna() if values.name == "y" else False
    if not (np.isfinite(parsed) | allowed).all():
        raise _refusal(values)
    _check_precision(values, parsed)
    return parsed
