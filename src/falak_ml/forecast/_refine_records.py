# SPDX-License-Identifier: SUL-1.0
"""Read and check the metadata saved beside a fine-tuned checkpoint."""

from collections import abc
import json
import pathlib
from typing import Any

import pandas as pd

JOINT = ("toto", "toto1", "tirex2")
_TEXT = ("freq", "origin", "history_end")


def _check_joint(record: dict[str, Any]) -> None:
    joint = record.get("joint", False)
    if not isinstance(joint, bool):
        raise ValueError("Invalid joint fit metadata.")
    if not joint:
        return
    series = record.get("joint_series")
    if (
        record["family"] not in JOINT
        or not isinstance(series, list)
        or not series
        or not all(isinstance(key, str) for key in series)
    ):
        raise ValueError("Invalid joint fit metadata.")


def _check_known(record: dict[str, Any]) -> None:
    known = record.get("known", [])
    if (
        not isinstance(known, list)
        or not all(isinstance(name, str) and name for name in known)
        or len(known) != len(set(known))
        or known
        and record["family"] not in ("toto", "tirex2")
    ):
        raise ValueError("Invalid known features in fit metadata.")


def chronos(path: pathlib.Path) -> dict[str, Any] | None:
    """Returns the record of a finetune_chronos fit, or None for others."""
    file = path / "falak_fit.json"
    record = json.loads(file.read_text(encoding="utf-8"))
    # That trainer keeps its weights beside the record and saves no family.
    found = isinstance(record, dict) and "cross_learning" in record
    return record if found else None


def read(path: pathlib.Path, families: abc.Container[str]) -> dict[str, Any]:
    """Requires a supported family and usable dates before loading a fit."""
    if chronos(path) is not None:
        raise ValueError(
            f"{path} holds a Chronos fit. Continue it with finetune_chronos."
        )
    record = json.loads((path / "falak_fit.json").read_text(encoding="utf-8"))
    if (
        not isinstance(record, dict)
        or not isinstance(record.get("family"), str)
        or record["family"] not in families
        or not all(isinstance(record.get(name), str) for name in _TEXT)
    ):
        raise ValueError("Invalid fit metadata.")
    _check_joint(record)
    _check_known(record)
    origin = pd.Timestamp(record["origin"])
    end = pd.Timestamp(record["history_end"])
    if origin.tz is not None or end.tz is not None or not origin > end:
        raise ValueError("Invalid fit metadata.")
    return record


def _check_features(record: dict[str, Any], future: pd.DataFrame) -> None:
    if record.get("known") and record["known"] != list(
        future.drop(columns=["unique_id", "ds"])
    ):
        raise ValueError("Expected the same known features in training order.")


def check_reuse(
    record: dict[str, Any], future: pd.DataFrame, freq: str
) -> None:
    """Rejects another frequency or other known features than in training."""
    if record["freq"] != freq:
        raise ValueError("Forecast frequency differs from the fit.")
    _check_features(record, future)


def check_continuation(
    record: dict[str, Any], family: str, freq: str, joint: bool
) -> None:
    """Requires the model family, frequency and joint setting of a fit."""
    if record["family"] != family or record["freq"] != freq:
        raise ValueError("Different model family or panel frequency.")
    if record.get("joint", False) != joint:
        raise ValueError("Continue with the previous joint setting.")


def check_cutoff(
    record: dict[str, Any], history: pd.DataFrame, future: pd.DataFrame
) -> None:
    """Rejects earlier windows even if the same labels were available."""
    if (
        record.get("joint")
        and sorted(history.unique_id.unique().tolist())
        != record["joint_series"]
    ):
        raise ValueError("Expected the same series as the joint fit.")
    _check_features(record, future)
    origin = future.attrs.get("forecast_origin", future.ds.min())
    if not origin >= pd.Timestamp(
        record["origin"]
    ) or not history.ds.max() >= pd.Timestamp(record["history_end"]):
        raise ValueError("Forecast window precedes the checkpoint fit cutoff.")
