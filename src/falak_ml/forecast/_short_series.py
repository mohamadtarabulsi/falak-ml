# SPDX-License-Identifier: SUL-1.0
"""Forecasts series that are too short for a predictor's validation windows.

These series stay out of training and model selection. Each fitted model
forecasts the ones that cover its inputs. The others repeat their last cycle.
"""

import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _local_recipes
from falak_ml.forecast import _predictor_minimum
from falak_ml.forecast import _row_errors
from falak_ml.forecast import _validation
from falak_ml.forecast.calendar_lags import seasonal_period
from falak_ml.forecast.data import DataSource, read_data
from falak_ml.forecast.neural import _Neural
from falak_ml.forecast.panel import _calendar, _normalize, _series_ids
from falak_ml.forecast.regression import _Regression

_KEYS = ["unique_id", "ds"]


def minimum(rows: int) -> int:
    """Checks a row count, where zero keeps every series in training."""
    if isinstance(rows, (int, np.integer)) and rows == 0:
        return int(rows)
    return _validation.positive(rows, "min_history")


def split(config, data: DataSource, tuning_data: DataSource | None = None):
    """Separates series below config.min_history rows in the training data.

    Returns:
        Training and tuning rows of the longer series, then all rows of the
        shorter ones as ShortSeries, or None if no minimum was set.
    """
    if not config.min_history:
        return data, tuning_data, None
    train = config.normalize(data)
    sizes = train.groupby("unique_id").size()
    names = sizes.index[sizes < config.min_history]
    if len(names) == len(sizes):
        raise ValueError(
            f"No series has min_history={config.min_history} rows. "
            f"{sizes.idxmax()} has {sizes.max()}"
        )
    parts = [train]
    if tuning_data is not None:
        parts.append(config.normalize(tuning_data))
        if set(parts[1]["unique_id"]) != set(sizes.index):
            raise ValueError("Expected the same IDs in data and tuning_data")
    masks = [part["unique_id"].isin(names) for part in parts]
    long = [
        part.loc[~mask].reset_index(drop=True)
        for part, mask in zip(parts, masks, strict=True)
    ]
    short = [part.loc[mask] for part, mask in zip(parts, masks, strict=True)]
    rows = pd.concat(short, ignore_index=True)
    held = long[1] if len(long) > 1 else None
    return long[0], held, ShortSeries(join(rows), config)


def restore(config, history: pd.DataFrame, table: dict, read):
    """Checks stored short series against the shared end date."""
    if not table["data"]:
        return ShortSeries(history.iloc[:0], config)
    rows = read(table)
    if set(rows["unique_id"]) & set(history["unique_id"]):
        raise ValueError("Short series repeat fitted series")
    checked = config.normalize(join(history, rows))
    keep = checked["unique_id"].isin(rows["unique_id"])
    return ShortSeries(checked.loc[keep].reset_index(drop=True), config)


def join(*parts: pd.DataFrame) -> pd.DataFrame:
    """Combines rows in the order of a stored history."""
    parts = [part for part in parts if len(part)] or list(parts[:1])
    rows = pd.concat(parts, ignore_index=True)
    return rows.sort_values(_KEYS, ignore_index=True)


def baseline(rows: pd.DataFrame, config) -> pd.DataFrame:
    """Repeats the last complete cycle, or the last value before one."""
    try:
        period = seasonal_period(config.freq)
    except ValueError:
        period = 1
    dates = _calendar(rows["ds"].max(), config.horizon + 1, config.freq)[1:]
    parts = []
    for name, history in rows.groupby("unique_id"):
        values = history["y"].to_numpy()
        cycle = values[-period:] if len(values) >= period else values[-1:]
        parts.append(
            pd.DataFrame(
                {
                    "unique_id": name,
                    "ds": dates,
                    "origin": dates[0],
                    "horizon": np.arange(1, config.horizon + 1, dtype=np.int64),
                    "reference": values[-1],
                    "prediction": np.resize(cycle, config.horizon),
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def _needed(recipe, config) -> int:
    """Counts the rows with which a fitted model can forecast a series."""
    if isinstance(recipe, _Neural):
        # Its weights are fixed, so it reads the context and trains no more.
        return recipe.context
    need = _predictor_minimum.requirement(recipe, 1, len(config.known))
    return need.rows(config.horizon)


def _covered(member, recipe, rows: pd.DataFrame, config) -> list[str]:
    """Finds series with enough rows and only labels seen in training."""
    pooled = isinstance(recipe, (_Regression, _Neural))
    if not pooled and _local_recipes.requires_panel(recipe):
        return []
    groups = rows.groupby("unique_id")
    sizes = groups.size()
    enough = sizes >= _needed(recipe, config)
    if pooled and config.categorical:
        labels = groups[list(config.categorical)].first()
        network = getattr(member, "network", None)
        levels = (
            member.categories
            if network is None
            else dict(network.fields.vocabulary)
        )
        for name, seen in levels.items():
            enough &= labels[name].isin(seen)
    return sizes.index[enough].tolist()


@dataclasses.dataclass(frozen=True)
class ShortSeries:
    """Histories kept out of training, with the predictor's settings."""

    rows: pd.DataFrame
    config: object

    def advance(self, new: pd.DataFrame) -> tuple[pd.DataFrame, "ShortSeries"]:
        """Appends its share of the new rows and returns the others."""
        mask = new["unique_id"].isin(self.rows["unique_id"].unique())
        rows = join(self.rows, new.loc[mask])
        others = new.loc[~mask].reset_index(drop=True)
        return others, dataclasses.replace(self, rows=rows)

    def select(self, ids) -> "ShortSeries":
        """Keeps the requested series."""
        keep = self.rows["unique_id"].isin(ids)
        rows = self.rows.loc[keep].reset_index(drop=True)
        return dataclasses.replace(self, rows=rows)

    def grid(self) -> pd.DataFrame:
        """Returns the future IDs and dates."""
        dates = _calendar(
            self.rows["ds"].max(), self.config.horizon + 1, self.config.freq
        )
        return pd.MultiIndex.from_product(
            [self.rows["unique_id"].unique(), dates[1:]], names=_KEYS
        ).to_frame(index=False)

    def forecast(self, member, recipe, future) -> pd.DataFrame:
        """Uses a fitted model where possible and the baseline elsewhere."""
        rows = self.rows
        covered = _covered(member, recipe, rows, self.config)
        ready = rows["unique_id"].isin(covered)
        parts = []
        if future is not None:
            self._check(future)
        if ready.any():
            inputs = None
            if future is not None:
                keep = future["unique_id"].isin(covered)
                inputs = future.loc[keep].reset_index(drop=True)
            history = rows.loc[ready].reset_index(drop=True)
            parts.append(member.transfer(history).predict(future=inputs))
        if not ready.all():
            parts.append(baseline(rows.loc[~ready], self.config))
        return pd.concat(parts, ignore_index=True)

    def _check(self, future: pd.DataFrame) -> None:
        """Requires inputs for the baseline series as well."""
        keys, expected = _normalize(future.assign(y=0.0), ()), self.grid()
        used = keys.loc[~_row_errors.later(keys, expected), _KEYS]
        if not used.sort_values(_KEYS, ignore_index=True).equals(expected):
            raise _row_errors.mismatch(keys, expected)


def panel(fit) -> pd.DataFrame:
    """Returns the history of every series, including short ones."""
    if fit.short is None:
        return fit.history
    return join(fit.history, fit.short.rows)


def grid(fit) -> pd.DataFrame:
    """Returns the future IDs and dates of every series."""
    if fit.short is None or fit.short.rows.empty:
        return fit.first.make_future_dataframe()
    if fit.history.empty:
        return fit.short.grid()
    return join(fit.first.make_future_dataframe(), fit.short.grid())


def predict(fit, source: pd.DataFrame | None, name: str) -> pd.DataFrame:
    """Forecasts with one member, then adds the short series."""
    member, short = fit.members[name], fit.short
    if short is None or short.rows.empty:
        return member.predict(future=source)
    extra = None
    if source is not None:
        source = source.assign(unique_id=_series_ids(source))
        keep = source["unique_id"].isin(short.rows["unique_id"])
        extra, source = source.loc[keep], source.loc[~keep]
    result = short.forecast(member, fit.recipes[name], extra)
    if fit.history.empty:
        return result
    return join(member.predict(future=source), result)


def without(fit, data: DataSource):
    """Drops short series from a fit and from its outcomes."""
    if fit.short is None:
        return fit, data
    source = read_data(data)
    keep = ~pd.Series(_series_ids(source), index=source.index).isin(
        fit.short.rows["unique_id"]
    )
    return dataclasses.replace(fit, short=None), source.loc[keep]


def report(fit) -> pd.DataFrame:
    """Lists how each model forecasts each series."""
    records = []
    if fit.short is not None:
        rows, config = fit.short.rows, fit.short.config
        sizes = rows.groupby("unique_id").size()
        for model, member in fit.members.items():
            covered = _covered(member, fit.recipes[model], rows, config)
            for name, size in sizes.items():
                method = "fitted" if name in covered else "baseline"
                records.append((name, size, model, method))
    result = pd.DataFrame(
        records, columns=["unique_id", "rows", "model", "method"]
    )
    return result.sort_values(["unique_id", "model"], ignore_index=True)


def reject(
    predictor,
    name: str,
    options=("min_history", "keep_ended", "missing_inputs"),
) -> None:
    """Stops wrappers that can't follow an option of the predictor."""
    # pylint: disable-next=protected-access
    config = predictor._config
    for option in options:
        if getattr(config, option):
            raise ValueError(f"{name} needs a Predictor without {option}")
