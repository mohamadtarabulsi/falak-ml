# SPDX-License-Identifier: SUL-1.0
"""Updates per-series autoregressions from newly published observations."""

from collections import abc
import dataclasses
import numbers

import numpy as np
import pandas as pd

from falak_ml.forecast import _frequencies
from falak_ml.forecast import _validation
from falak_ml.forecast.data import DataSource
from falak_ml.forecast import panel

_KEYS = ["unique_id", "ds"]


def _positive(value: float, name: str) -> float:
    """Checks positive finite hyperparameters without coercing text."""
    if (
        isinstance(value, (bool, np.timedelta64))
        or not isinstance(value, numbers.Real)
        or not float(np.finfo(float).smallest_subnormal)
        <= value
        <= float(np.finfo(float).max)
    ):
        raise ValueError(f"{name} must be positive and finite")
    return float(value)


def _release(
    rows: pd.DataFrame, origin: pd.Timestamp
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keeps each series behind the first unreleased target in the panel."""
    late = rows.loc[rows["available_at"] >= origin, "ds"]
    stop = origin if late.empty else late.min()
    ready = rows["ds"] < stop
    history = rows.loc[ready, [*_KEYS, "y"]].sort_values(_KEYS)
    return history, rows.loc[~ready].reset_index(drop=True)


@dataclasses.dataclass(frozen=True, eq=False)
class _Fit:
    """Retains a lag buffer and a compressed weighted design per series."""

    tail: np.ndarray
    center: np.ndarray
    factor: np.ndarray
    weight: float
    slopes: np.ndarray


def _slopes(factor: np.ndarray, alpha: float) -> np.ndarray:
    """Adds a fixed ridge penalty after discounting the observations."""
    width = factor.shape[-1] - 1
    penalty = np.sqrt(alpha) * np.eye(width, width + 1)
    slopes = []
    for rows in factor:
        design = np.vstack((rows, penalty))
        slopes.append(
            np.linalg.lstsq(design[:, :-1], design[:, -1], rcond=None)[0]
        )
    return np.stack(slopes)


@dataclasses.dataclass(frozen=True)
class _Regression:
    """Maintains a square-root least squares fit without storing old rows."""

    lags: tuple[int, ...]
    alpha: float
    forgetting: float

    def extend(self, values: np.ndarray, previous: _Fit | None = None) -> _Fit:
        """Appends only the new one-step examples in chronological order."""
        width = max(self.lags)
        if previous is not None:
            values = np.column_stack((previous.tail, values))
        count = values.shape[1] - width
        if count <= 0:
            raise ValueError(
                f"Need at least {width + 1} published periods per series"
            )
        features = [values[:, width - lag : -lag] for lag in self.lags]
        block = np.stack([*features, values[:, width:]], axis=-1)
        decay = self.forgetting**count
        weights = self.forgetting ** np.arange(count - 1, -1, -1)
        prior = 0.0 if previous is None else decay * previous.weight
        weight = prior + weights.sum()
        anchor = block[:, 0] if previous is None else previous.center
        center = anchor + np.einsum(
            "i,sij->sj", weights / weight, block - anchor[:, None]
        )
        rows = np.sqrt(weights)[None, :, None] * (block - center[:, None])
        if previous is not None:
            # Recenter the old design with one extra row. Its squared norm
            # accounts for the shift in the weighted mean of each series.
            shift = np.sqrt(prior) * (previous.center - center)
            rows = np.concatenate(
                (np.sqrt(decay) * previous.factor, shift[:, None], rows),
                axis=1,
            )
        factor = np.linalg.qr(rows, mode="r")
        if not np.isfinite(factor).all():
            raise ValueError("Scale targets before fitting the online model")
        slopes = _slopes(factor, self.alpha)
        return _Fit(values[:, -width:].copy(), center, factor, weight, slopes)

    def forecast(self, fit: _Fit, steps: int) -> np.ndarray:
        """Rolls forward in a separate buffer, leaving the fit unchanged."""
        width = max(self.lags)
        values = np.empty((len(fit.tail), width + steps))
        values[:, :width] = fit.tail
        lags = np.asarray(self.lags)
        for index in range(width, width + steps):
            inputs = values[:, index - lags] - fit.center[:, :-1]
            values[:, index] = fit.center[:, -1] + np.sum(
                inputs * fit.slopes, axis=1
            )
        if not np.isfinite(values).all():
            raise ValueError("Online model produced nonfinite predictions")
        return values[:, width:]


class OnlineForecaster:
    """A fitted online autoregression created by fit_online."""

    def __init__(self, model: _Regression, batch: panel.Panel) -> None:
        history, pending = _release(batch.frame, batch.next_date)
        self._ids = history["unique_id"].unique()
        if history.empty:
            raise ValueError("No common published history before origin")
        self._model = model
        self._freq = batch.freq
        self._origin = batch.next_date
        self._pending = pending
        self._train_end = history["ds"].max()
        self._count = history["ds"].nunique()
        values = history["y"].to_numpy().reshape(len(self._ids), -1)
        with np.errstate(over="ignore", invalid="ignore"):
            self._fit = model.extend(values)

    @property
    def origin(self) -> pd.Timestamp:
        """Returns the first forecast date as a timezone-naive UTC timestamp."""
        return self._origin

    def update(self, new_data: DataSource) -> "OnlineForecaster":
        """Advances the origin and learns from newly released labels.

        Args:
            new_data: Table or data path of consecutive observations beginning
                at origin, with all original series and optional available_at.

        Returns:
            The same forecaster, updated in place.

        Raises:
            ValueError: For invalid data, gaps, overlaps or changed series.
        """
        batch = panel.prepare(new_data, freq=self._freq)
        if batch.dates[0] != self.origin:
            raise ValueError(f"Update must start at {self.origin}")
        rows = batch.frame
        if not np.array_equal(self._ids, rows["unique_id"].unique()):
            raise ValueError("Update must include exactly the original series")
        if not self._pending.empty:
            rows = pd.concat([self._pending, rows], ignore_index=True)
        history, pending = _release(rows, batch.next_date)
        if not history.empty:
            values = history["y"].to_numpy().reshape(len(self._ids), -1)
            with np.errstate(over="ignore", invalid="ignore"):
                self._fit = self._model.extend(values, self._fit)
            self._count += values.shape[1]
            self._train_end = history["ds"].max()
        self._pending = pending
        self._origin = batch.next_date
        return self

    def predict(self, horizon: int) -> pd.DataFrame:
        """Predicts without advancing the origin or training on guesses.

        Args:
            horizon: Positive number of periods to forecast.

        Returns:
            One row per series and lead, with point predictions, last released
            values, training cutoffs and the number of pending bridge periods.

        Raises:
            ValueError: For an invalid horizon or nonfinite predictions.
        """
        horizon = _validation.positive(horizon, "horizon")
        dates = pd.date_range(
            self.origin, periods=horizon, freq=_frequencies.rule(self._freq)
        ).as_unit("ns")
        bridge = self._pending["ds"].nunique()
        with np.errstate(over="ignore", invalid="ignore"):
            points = self._model.forecast(self._fit, bridge + horizon)
        grid = pd.MultiIndex.from_product(
            [self._ids, dates], names=_KEYS
        ).to_frame(index=False)
        return grid.assign(
            origin=self.origin,
            horizon=np.tile(
                np.arange(1, horizon + 1, dtype=np.int64), len(self._ids)
            ),
            reference=np.repeat(self._fit.tail[:, -1], horizon),
            train_end=self._train_end,
            n_train=self._count,
            bridge=bridge,
            model="online_ridge",
            prediction=points[:, bridge:].ravel(),
        )


def fit_online(
    data: DataSource,
    *,
    freq: str = "D",
    lags: abc.Sequence[int] = (1, 2, 7, 14),
    alpha: float = 1.0,
    forgetting: float = 1.0,
) -> OnlineForecaster:
    """Fits one incremental ridge autoregression per series.

    Args:
        data: Table or data path with ds, y and optional unique_id and
            available_at. All series must share a dense calendar. Requires
            more published periods than the longest lag.
        freq: Positive pandas frequency for observations and forecasts.
        lags: Distinct positive offsets from the target being predicted.
        alpha: Positive penalty on squared slopes. The intercept is unpenalized.
        forgetting: Weight retained for each additional period of age in
            (0, 1]. The default weights all released examples equally.

    Returns:
        A fitted model with update and predict methods.

    Raises:
        ValueError: For invalid parameters, invalid panels or short histories.
    """
    if isinstance(lags, str) or not isinstance(lags, abc.Sequence) or not lags:
        raise ValueError("Provide a nonempty sequence of lags")
    offsets = tuple(_validation.positive(lag, "lag") for lag in lags)
    if len(set(offsets)) != len(offsets):
        raise ValueError("Lags must be distinct")
    alpha = _positive(alpha, "alpha")
    forgetting = _positive(forgetting, "forgetting")
    if forgetting > 1:
        raise ValueError("forgetting must be at most one")
    model = _Regression(offsets, alpha, forgetting)
    return OnlineForecaster(model, panel.prepare(data, freq=freq))
