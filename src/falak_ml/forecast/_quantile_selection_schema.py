# SPDX-License-Identifier: SUL-1.0
"""Validation of saved out-of-fold evidence against Predictor history."""

import numpy as np
import pandas as pd

from falak_ml.forecast import _output
from falak_ml.forecast import _predictor_calibration as calibration
from falak_ml.forecast import _quantile_selection as selection

COLUMNS = (
    "unique_id",
    "ds",
    "origin",
    "horizon",
    "reference",
    "prediction",
    "bridge",
    "train_end",
    "n_train",
    "model",
    "actual",
    "available_at",
)
_DATES = ("ds", "origin", "train_end", "available_at")
_TIMESTAMP = (
    r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,9})?"
)
_INTEGERS = ("horizon", "bridge", "n_train")
_REALS = ("reference", "prediction", "actual")


def decode(records) -> pd.DataFrame:
    """Decodes a fixed-width table without user-provided dtypes or indexes."""
    if not records or any(
        not isinstance(row, list) or len(row) != len(COLUMNS) for row in records
    ):
        raise ValueError("Expected point forecasts with all fields")
    rows = pd.DataFrame(records, columns=COLUMNS)
    for key in ("model", "unique_id", *_DATES):
        if pd.api.types.infer_dtype(rows[key], skipna=False) != "string":
            raise ValueError(f"Expected {key} strings")
    for key in _DATES:
        if not rows[key].str.fullmatch(_TIMESTAMP).all():
            raise ValueError(f"Invalid {key} timestamps")
        dates = pd.to_datetime(rows[key], format="ISO8601")
        rows[key] = dates.dt.as_unit("ns")
    if any(rows[key].dtype != np.int64 for key in _INTEGERS):
        raise ValueError("Invalid integer forecast fields")
    for key in _REALS:
        if rows[key].dtype != np.float64 or not np.isfinite(rows[key]).all():
            raise ValueError(f"Invalid numeric {key}")
    return rows


def _common(rows, horizon):
    """Checks that every candidate forecasts exactly the same complete leads."""
    names = rows["model"].unique()
    _output.lineup(dict.fromkeys(names, repr))
    facts = rows.drop(columns=["model", "prediction"])
    expected = facts[rows["model"].eq(names[0])].reset_index(drop=True)
    if len(expected) * len(names) != len(rows):
        raise ValueError("Unequal candidate forecast counts")
    for _, frame in facts.groupby(rows["model"], sort=False):
        if not frame.reset_index(drop=True).equals(expected):
            raise ValueError("Unpaired candidate forecasts")
    keys = ["unique_id", "origin"]
    if (
        expected.duplicated([*keys, "horizon"]).any()
        or not expected["horizon"].between(1, horizon).all()
        or not expected.groupby(keys).size().eq(horizon).all()
    ):
        raise ValueError("Incomplete or duplicate forecast leads")
    return expected


def _history(frame, history):
    """Matches the targets and most recent contiguous release at each origin."""
    index = pd.MultiIndex.from_frame(history[["unique_id", "ds"]])

    def positions(column):
        keys = pd.MultiIndex.from_arrays([frame["unique_id"], frame[column]])
        loc = index.get_indexer(keys)
        if (loc < 0).any():
            raise ValueError(f"Unknown forecast {column}")
        return loc

    target, origin, end = map(positions, ("ds", "origin", "train_end"))
    grouped = history.groupby("unique_id")
    released = grouped["available_at"].cummax().to_numpy()
    issued = frame["origin"].to_numpy()
    if (
        (end >= origin).any()
        or (released[end] >= issued).any()
        or (released[end + 1] < issued).any()
    ):
        raise ValueError("Invalid training release cutoff")
    for column, values in (
        ("horizon", target - origin + 1),
        ("bridge", origin - end - 1),
        ("n_train", grouped.cumcount().to_numpy()[end] + 1),
        ("reference", history["y"].to_numpy()[end]),
        ("actual", history["y"].to_numpy()[target]),
        ("available_at", history["available_at"].to_numpy()[target]),
    ):
        if not np.array_equal(frame[column], values):
            raise ValueError(f"Forecast {column} disagrees with history")


def check(fit, rows, horizon, winner, windows):
    """Checks disjoint held-out calibration and the winner's validation rows."""
    if (
        not isinstance(winner, str)
        or fit.counts != {winner: 1}
        or set(fit.members) != {winner}
        or fit.calibration_history is not None
        or fit.calibration is None
    ):
        raise ValueError("Expected a single calibrated selection winner")
    calibration.check(fit, horizon)
    dates = sorted(rows["origin"].unique())
    if (
        windows >= len(dates)
        or rows["available_at"].max() >= fit.calibration["origin"].min()
    ):
        raise ValueError("Invalid warmup or calibration split")
    frame = _common(rows, horizon)
    _history(frame, fit.history)
    scored = rows["origin"].isin(dates[-windows:])
    evidence = selection.with_ensemble(rows[scored & rows["model"].eq(winner)])
    if not evidence.equals(fit.validation):
        raise ValueError("Predictor validation disagrees with selection")
