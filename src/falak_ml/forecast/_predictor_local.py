# SPDX-License-Identifier: SUL-1.0
"""Issue local forecasts from a predictor's released, append-only history."""

from collections import abc
import dataclasses
import functools

import numpy as np
import pandas as pd

from falak_ml.forecast import _alike
from falak_ml.forecast import _horizon_features as horizon_features
from falak_ml.forecast import _local_recipes
from falak_ml.forecast import _messy_text
from falak_ml.forecast import _model_costs
from falak_ml.forecast import _observed
from falak_ml.forecast import _output
from falak_ml.forecast import _quantile_inputs
from falak_ml.forecast import _ragged
from falak_ml.forecast import _row_errors
from falak_ml.forecast import _sample_weights
from falak_ml.forecast import _shared
from falak_ml.forecast import _short_gaps
from falak_ml.forecast import _side_by_side
from falak_ml.forecast import _validation
from falak_ml.forecast import _zones
from falak_ml.forecast.data import DataSource
from falak_ml.forecast.demand import _Demand
from falak_ml.forecast.kalman import _observation_order
from falak_ml.forecast.panel import _calendar
from falak_ml.forecast.panel import _check_rows
from falak_ml.forecast.pretrained import _Projection

_KEYS = ["unique_id", "ds"]


def _forecast(
    recipe, history, future, *, known, inputs, freq, origin, sample_weight
):
    """Gives each fit the same feature and release contract as run()."""
    observed = history[[*_KEYS, "y", *known]].reset_index(drop=True)
    requested = future[_KEYS + known].reset_index(drop=True)
    observed.attrs = {
        "forecast_releases": _shared.times(history["available_at"])
    }
    requested.attrs = {"forecast_origin": origin}
    if known:
        observed.attrs["forecast_known_at"] = _shared.times(history["known_at"])
    starts = observed.groupby("unique_id", observed=True)["ds"].min()
    if starts.nunique() > 1:
        observed.attrs["forecast_unequal_starts"] = True
    _short_gaps.mark(observed, history)
    _sample_weights.mark(observed, history, sample_weight)
    if inputs:
        _observed.carry(observed, history, freq, tuple(known), **inputs)
    _zones.noted(observed, history)
    grid = requested[_KEYS].copy()
    return _output.aligned(grid, recipe(observed, requested, freq=freq))


def training_inputs(config) -> dict:
    """Lists the training inputs that a predictor offers to local recipes."""
    return dict(
        known=config.known,
        sample_weight=config.sample_weight,
        known_by_horizon=config.known_by_horizon,
    )


@dataclasses.dataclass(frozen=True, eq=False)
class LocalMember:
    """A forecasting recipe refitted on released history at prediction time."""

    recipe: abc.Callable
    history: pd.DataFrame = dataclasses.field(repr=False)
    horizon: int
    freq: str
    _reserved: frozenset[str] = frozenset()
    known: tuple[str, ...] = dataclasses.field(default=(), kw_only=True)
    sample_weight: str | None = dataclasses.field(default=None, kw_only=True)
    known_by_horizon: horizon_features.Plan = dataclasses.field(
        default=(), kw_only=True
    )
    inputs: dict[str, tuple[str, ...]] | None = dataclasses.field(
        default=None, kw_only=True
    )

    @property
    def _ids(self) -> tuple[str, ...]:
        return tuple(sorted(self.history["unique_id"].unique()))

    @property
    def _leads(self) -> tuple[int, ...]:
        return tuple(range(1, self.horizon + 1))

    @property
    def origin(self) -> pd.Timestamp:
        """Returns the first target after the shared observation cutoff."""
        return _calendar(self.history["ds"].max(), 2, self.freq)[-1]

    @property
    def _schema(self) -> _ragged.Schema:
        names = _ragged.names(self.known)
        return _ragged.Schema(
            self.freq, names, (), (), (), self.known_by_horizon
        )

    def validate(self) -> None:
        """Validates restored predictor state and all training release dates."""
        _validation.positive(self.horizon, "horizon")
        if not callable(self.recipe):
            raise ValueError("Expected a forecast function")
        if (
            not isinstance(self.history, pd.DataFrame)
            or self.history.empty
            or not self.history.columns.is_unique
            or not set(_KEYS + ["y", "available_at"]).issubset(self.history)
        ):
            raise ValueError("Expected normalized local history")
        frame = self._schema.history(self.history)
        if isinstance(self.recipe, _Projection):
            minimum = self.recipe.weights.shape[0]
            if frame.groupby("unique_id").size().min() < minimum:
                raise ValueError(
                    f"Model needs {minimum} released observations per series."
                )
        if _local_recipes.batches(self.recipe):
            _check_rows(frame, self.freq, allow_unequal_starts=True)
        elif _local_recipes.requires_panel(self.recipe):
            dates = _check_rows(frame, self.freq)[:-1]
            spec = _local_recipes.encode(self.recipe)
            if spec["name"] == "kalman":
                system = spec["parameters"]["system"]
                _observation_order(
                    pd.Index(self._ids),
                    system["series"],
                    len(system["observation"]),
                )
            elif spec["name"] == "varima":
                if len(self._ids) < 2:
                    raise ValueError("VARIMA requires at least two series")
            elif (
                spec["name"] == "direction"
                and len(dates) < self.recipe.spec.width + self.horizon
            ):
                raise ValueError("Insufficient history for direction model")
        if isinstance(self.recipe, _Demand):
            self.recipe.check_frequency(self.freq)
            self.recipe.validate(
                frame["y"].min(),
                frame.groupby("unique_id").size().min(),
                self.horizon,
            )
        keys = self.history[_KEYS].reset_index(drop=True)
        if not _messy_text.same_rows(frame[_KEYS], keys):
            raise ValueError("Expected sorted, normalized local history")
        if not isinstance(self._reserved, frozenset) or any(
            not isinstance(key, str) or not key.strip()
            for key in self._reserved
        ):
            raise ValueError("Expected a set of reserved series names")
        if self._reserved.intersection(self._ids):
            raise ValueError("Transfer requires new, disjoint series IDs")

    def _steps(self, horizon: int | None) -> int:
        steps = self.horizon if horizon is None else horizon
        steps = _validation.positive(steps, "horizon")
        if steps > self.horizon:
            raise ValueError("Requested horizon exceeds the fitted horizon")
        return steps

    def make_future_dataframe(self, horizon: int | None = None) -> pd.DataFrame:
        """Builds one row per series and future date, sorted by key."""
        dates = _calendar(self.origin, self._steps(horizon), self.freq)
        return pd.MultiIndex.from_product(
            (self._ids, dates), names=_KEYS
        ).to_frame(index=False)

    def _call(
        self, history: pd.DataFrame, future: pd.DataFrame
    ) -> functools.partial:
        """Prepares a forecast of some series that other processes can make."""
        recipe = self.recipe
        if self.known_by_horizon:
            recipe = _quantile_inputs.by_lead(
                recipe,
                pd.concat([history, future]),
                self._schema,
                self.sample_weight,
                future["ds"].nunique(),
            )
        return functools.partial(
            _forecast,
            recipe,
            history,
            future,
            known=list(self.known),
            inputs=self.inputs,
            freq=self.freq,
            origin=self.origin,
            sample_weight=self.sample_weight,
        )

    def _forecast_alike(self, inputs: pd.DataFrame) -> pd.Series:
        """Passes series with the same dates together, as validation does."""
        rows = self.history[[*_KEYS, "available_at"]]
        last = ~rows["unique_id"].duplicated(keep="last")
        rows = rows.assign(
            origin=rows["ds"].shift(-1).where(~last, self.origin)
        )
        train, wanted = _alike.Rows(self.history), _alike.Rows(inputs)
        groups = _alike.groups(
            rows,
            rows[last].assign(origin=self.origin),
            _model_costs.series(self.recipe, rows),
        )
        grids = [wanted.of(names) for names in groups]
        calls = [
            self._call(train.of(names), grid)
            for names, grid in zip(groups, grids, strict=True)
        ]
        seconds = _model_costs.one_date(self.recipe, len(rows), self.horizon)
        values = _side_by_side.results(calls, seconds)
        return pd.concat(
            [
                pd.Series(part, index=grid.index)
                for part, grid in zip(values, grids, strict=True)
            ]
        ).sort_index()

    def predict(
        self,
        horizon: int | None = None,
        *,
        future: DataSource | None = None,
    ) -> pd.DataFrame:
        """Fits related targets together and independent series separately."""
        self.validate()
        steps = self._steps(horizon)
        result = self.make_future_dataframe(steps)
        if future is None:
            if self.known:
                raise _row_errors.absent(self.known)
            inputs = result
        else:
            inputs = self._schema.future(
                future, result, self.origin, range(1, steps + 1)
            )
        if _local_recipes.batches(self.recipe) or _local_recipes.requires_panel(
            self.recipe
        ):
            predictions = self._call(self.history, inputs)()
        else:
            predictions = self._forecast_alike(inputs).to_numpy()
        series = self.history.groupby("unique_id", sort=True)
        last = series["y"].last().to_numpy(dtype=float)
        result["origin"] = self.origin
        result["horizon"] = np.tile(
            np.arange(1, steps + 1, dtype=np.int64), len(last)
        )
        result["reference"] = np.repeat(last, steps)
        result["prediction"] = predictions
        return result

    def update(self, data: pd.DataFrame) -> "LocalMember":
        """Appends normalized observations beginning at this forecast origin."""
        if set(data) != set(self.history) or not data.columns.is_unique:
            raise ValueError("Expected the same columns for local updates")
        starts = data.groupby("unique_id")["ds"].min()
        if tuple(starts.index) != self._ids or not starts.eq(self.origin).all():
            raise ValueError("Updates must start at origin for every series")
        frame = pd.concat([self.history, data], ignore_index=True)
        result = dataclasses.replace(
            self, history=frame.sort_values(_KEYS, ignore_index=True)
        )
        result.validate()
        return result

    def transfer(self, history: pd.DataFrame) -> "LocalMember":
        """Uses the recipe on fresh IDs with an equal or later issue date."""
        if set(history) != set(self.history):
            raise ValueError("Expected the same columns for local transfer")
        result = dataclasses.replace(
            self,
            history=history.copy(),
            _reserved=self._reserved.union(self._ids),
        )
        result.validate()
        if result.origin < self.origin:
            raise ValueError("Transfer cannot move the forecast origin back")
        return result


def needs_panel(members) -> bool:
    """Returns whether a predictor contains a joint forecasting recipe."""
    return any(
        isinstance(member, LocalMember)
        and _local_recipes.requires_panel(member.recipe)
        for member in members.values()
    )
