# SPDX-License-Identifier: SUL-1.0
"""Opens saved checkpoint fits as forecasters."""

import functools
import os
import pathlib
from typing import Any

import pandas as pd

from falak_ml.forecast import _checkpoint_forecast
from falak_ml.forecast import _observed
from falak_ml.forecast import _refine_records
from falak_ml.forecast import _refine_tirex
from falak_ml.forecast import chronos
from falak_ml.forecast import patchtstfm
from falak_ml.forecast import t0
from falak_ml.forecast import timesfm
from falak_ml.forecast import timesfm3
from falak_ml.forecast import tirex
from falak_ml.forecast import toto
from falak_ml.forecast import toto1
from falak_ml.forecast._types import Forecaster

_PREDICTORS = {
    "patchtstfm": (
        patchtstfm.patchtstfm_model,
        patchtstfm.patchtstfm_quantiles,
    ),
    "t0": (t0.t0_model, t0.t0_quantiles),
    "timesfm": (timesfm.timesfm_model, timesfm.timesfm_quantiles),
    # The trainer has already asked for the license acknowledgement.
    "timesfm3": tuple(
        functools.partial(factory, acknowledge_license=True)
        for factory in (timesfm3.timesfm3_model, timesfm3.timesfm3_quantiles)
    ),
    "tirex": (_refine_tirex.point, _refine_tirex.distribution),
    "tirex2": (tirex.tirex2_model, tirex.tirex2_quantiles),
    "toto": (toto.toto_model, toto.toto_quantiles),
    "toto1": (toto1.toto1_model, toto1.toto1_quantiles),
}


def _open_chronos(
    path: pathlib.Path,
    record: dict[str, Any],
    device: str,
    options: dict[str, Any] | None,
) -> Forecaster:
    """Restores a finetune_chronos fit, which checks its own cutoff."""
    point = options is None
    factory = chronos.chronos_model if point else chronos.chronos_quantiles
    forecast = factory(
        path,
        device=device,
        covariates=record.get("covariates", False),
        cross_learning=record["cross_learning"],
        # Shared context needs the whole panel in one batch, as in training.
        batch_size=max(32, record["batch_size"]),
        **(options or {}),
    )

    @_observed.reader
    def predict(
        history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> pd.DataFrame:
        _refine_records.check_reuse(record, future, freq)
        return forecast(history, future, freq=freq)

    return predict


def load(
    path: str | os.PathLike[str],
    device: str,
    options: dict[str, Any] | None,
) -> Forecaster:
    """Restores a native forecaster and guards each reuse at its own origin."""
    path = pathlib.Path(path).resolve()
    record = _refine_records.chronos(path)
    if record is not None:
        return _open_chronos(path, record, device, options)
    metadata = _refine_records.read(path, _PREDICTORS)
    family = metadata["family"]
    if family != "toto1" and options is not None:
        options = {"quantiles": options["quantiles"]}
    factory = _PREDICTORS[family][int(options is not None)]
    if metadata.get("joint"):
        options = {**(options or {}), "joint": True}
    if family == "toto" and metadata.get("known"):
        options = {**(options or {}), "covariates": True}
    forecast = factory(path / "weights", device=device, **(options or {}))

    @_observed.reader
    def predict(
        history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> pd.DataFrame:
        _refine_records.check_reuse(metadata, future, freq)
        _refine_records.check_cutoff(metadata, history, future)
        if family == "timesfm":  # It reads one length at a time.
            return _checkpoint_forecast.by_length(
                forecast, history, future, freq
            )
        return forecast(history, future, freq=freq)

    return predict
