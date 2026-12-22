# SPDX-License-Identifier: SUL-1.0
"""Read numeric panel columns without accepting precision loss."""

import decimal

import numpy as np
import pandas as pd


def _check_precision(values: pd.Series, parsed: pd.Series) -> None:
    """Rejects underflow and integer rounding near the binary64 limit."""
    # Above 2**53 consecutive integers can map to the same float. Check the
    # boundary too, since 2**53 + 1 rounds down to 2**53.
    check = parsed.eq(0) | parsed.abs().ge(2**53)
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


def numeric_column(values: pd.Series) -> pd.Series:
    """Reads finite real numbers and permits blank targets for future rows."""
    message = f"{values.name} requires finite numeric values"
    if values.dtype == np.dtype(float):
        valid = np.isfinite(values.to_numpy())
        if values.name == "y":
            valid |= np.isnan(values.to_numpy())
        if not valid.all():
            raise ValueError(message)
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
        raise ValueError(message)
    try:
        # Direct conversion preserves small decimals in fixed-point notation.
        numbers = values.to_numpy(dtype=float, na_value=np.nan)
        parsed = pd.Series(numbers, index=values.index, name=values.name)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(message) from error
    allowed = values.isna() if values.name == "y" else False
    if not (np.isfinite(parsed) | allowed).all():
        raise ValueError(message)
    _check_precision(values, parsed)
    return parsed
