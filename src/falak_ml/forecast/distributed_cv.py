# SPDX-License-Identifier: SUL-1.0
"""Rolling-origin forecasts with scheduled global fits on Dask workers."""

from collections import abc
import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _distributed_history
from falak_ml.forecast import _distributed_static
from falak_ml.forecast import _output
from falak_ml.forecast import _prediction_hooks as hooks
from falak_ml.forecast import _ragged
from falak_ml.forecast import _validation
from falak_ml.forecast import distributed
from falak_ml.forecast import fitted
from falak_ml.forecast import regression_cv
from falak_ml.forecast import runner
from falak_ml.forecast.data import DataSource, read_data
from falak_ml.forecast.pooled import _Pooled
from falak_ml.forecast.regression import _cutoffs

# The validation panel has already checked feature releases at the true
# forecast origin, which can be later than the first date we must predict.
# pylint: disable=protected-access


def _interval(
    refit: bool | int,
    before_predict: hooks.Before | None,
    after_predict: hooks.After | None,
) -> int | None:
    """Validates the shared refit and prediction controls."""
    if isinstance(refit, bool):
        interval = 1 if refit else None
    else:
        interval = _validation.positive(refit, "refit")
    if before_predict is not None and not callable(before_predict):
        raise TypeError("Expected callable before_predict")
    if after_predict is not None and not callable(after_predict):
        raise TypeError("Expected callable after_predict")
    return interval


def _training(
    history: pd.DataFrame,
    future: pd.DataFrame,
    freq: str,
    inputs: regression_cv._Inputs,
    static: tuple[str, ...] = (),
) -> tuple[pd.DataFrame, _ragged.Schema, np.ndarray | None]:
    """Restores publication timestamps and computes simulated origins."""
    history = inputs.training(history, future.attrs["forecast_origin"])
    known = tuple(name for name in future if name not in {"unique_id", "ds"})
    schema = _ragged.Schema(freq, known, static, (), ())
    if known:
        history["known_at"] = pd.DatetimeIndex(
            history.attrs["forecast_known_at"]
        )
    if "forecast_releases" in history.attrs:
        history["available_at"] = pd.DatetimeIndex(
            history.attrs["forecast_releases"]
        )
    # Avoid broadcasting the entire panel's release metadata with each slice.
    history.attrs.clear()
    cutoffs = None
    if future["ds"].iloc[0] < future.attrs["forecast_origin"]:
        dates = history["ds"].drop_duplicates().to_numpy()
        cutoffs = _cutoffs(dates, future)
    return history, schema, cutoffs


def _train(
    model: _Pooled,
    history: pd.DataFrame,
    future: pd.DataFrame,
    freq: str,
    steps: int,
    inputs: regression_cv._Inputs,
    static: tuple[str, ...] = (),
) -> distributed.FittedDistributed:
    """Replays a fold's publication delay at every simulated training origin."""
    history, schema, cutoffs = _training(history, future, freq, inputs, static)
    local = _distributed_history.fit_frame(
        history,
        model,
        schema,
        steps,
        cutoffs=cutoffs,
        sample_weight=inputs.sample_weight,
    )
    return distributed.FittedDistributed(local, model.client, model.partitions)


def direct(
    model: _Pooled,
    history: pd.DataFrame,
    future: pd.DataFrame,
    freq: str,
) -> pd.DataFrame:
    """Fits the full regression on the runner's publication-aware grid."""
    steps = future["ds"].nunique()
    columns = tuple(name for name in future if name not in {"unique_id", "ds"})
    inputs = regression_cv._Inputs(pd.DataFrame(), columns, (), None, steps)
    state = _train(model, history, future, freq, steps, inputs)
    return state._predict_frame(future, steps, None, None)


@dataclasses.dataclass
class _Fold:
    """Maintains one model's trees and lag state across ordered origins."""

    model: _Pooled
    interval: int | None
    before_predict: hooks.Before | None
    after_predict: hooks.After | None
    inputs: regression_cv._Inputs
    fixed: pd.DataFrame | None
    state: distributed.FittedDistributed | None = None
    index: int = 0

    def __call__(
        self, history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> pd.DataFrame:
        """Refreshes the lag context only from newly released observations."""
        history = _distributed_static.attach(history, self.fixed)
        steps = future["ds"].nunique()
        if self.state is None or (
            self.interval is not None and self.index % self.interval == 0
        ):
            self.state = _train(
                self.model,
                history,
                future,
                freq,
                steps,
                self.inputs,
                () if self.fixed is None else tuple(self.fixed.columns),
            )
        else:
            updates = history[history["ds"] >= self.state.origin]
            if not updates.empty:
                self.state._local._advance(updates)
        self.index += 1
        return self.state._predict_frame(
            future, steps, self.before_predict, self.after_predict
        )


def distributed_backtest(
    data: DataSource,
    models: abc.Mapping[str, _Pooled],
    *,
    horizon: int | abc.Sequence[int],
    windows: int,
    step: int | None = None,
    refit: bool | int = True,
    freq: str = "D",
    known: abc.Sequence[str] = (),
    static: abc.Sequence[str] = (),
    max_history: int | None = None,
    sample_weight: str | None = None,
    level: float | None = 0.9,
    calibration_window: int | None = None,
    before_predict: hooks.Before | None = None,
    after_predict: hooks.After | None = None,
) -> pd.DataFrame:
    """Evaluates global Dask models on the same windows as backtest.

    Args:
        data: Regular panel with a shared calendar and optional available_at.
        models: Named distributed_model configurations for squared-error fits.
        horizon: Number of scored steps or increasing leads to report.
        windows: Number of historical origins.
        step: Periods between origins, defaulting to horizon.
        refit: True trains at every origin, False only at the first. A positive
            integer trains at the first and every such number of origins.
            Lag state always advances on newly released targets.
        freq: Pandas calendar frequency.
        known: Numeric covariates with a known_at publication time.
        static: Constant numeric attributes known before the series starts.
        max_history: History limit per series. Between fits this must cover
            all newly released observations.
        sample_weight: Optional nonnegative weight column available with
            each target. Only fits use weights. Scoring remains unweighted.
        level: Nominal interval coverage or None for point forecasts.
        calibration_window: Maximum released errors used per calibration group.
        before_predict: Receives all IDs' features as a DataFrame and returns
            finite features with identical index and columns.
        after_predict: Receives and returns a finite Series of predictions in
            target units with identical index. Recursion uses these values.
            Both hooks run locally once per step per model, including
            steps bridging publication delays. Only scored steps are returned.

    Returns:
        Historical forecasts, labels and optional calibrated intervals in the
        standard backtest format, ready for scoring.
    """
    requested = fitted._training_leads(horizon, "direct")
    horizon = requested[-1]
    interval = _interval(refit, before_predict, after_predict)
    columns = _ragged.names(known)
    source = pd.DataFrame()
    fixed = None
    attrs = _ragged.names(static)
    if sample_weight is not None or attrs:
        data = read_data(data).reset_index(drop=True)
        fixed = _distributed_static.extract(data, attrs, columns, sample_weight)
    if sample_weight is not None:
        source = regression_cv._indexed_inputs(data)
    inputs = regression_cv._Inputs(source, columns, (), sample_weight, horizon)
    folds = {}
    for name, model in _output.lineup(models).items():
        distributed._validate(model)
        folds[name] = _Fold(
            model, interval, before_predict, after_predict, inputs, fixed
        )
    result = runner.backtest(
        data,
        folds,
        horizon=horizon,
        windows=windows,
        step=step,
        freq=freq,
        known=columns,
        max_history=max_history,
        level=level,
        calibration_window=calibration_window,
    )
    if len(requested) == horizon:
        return result
    return result.loc[result["horizon"].isin(requested)]
