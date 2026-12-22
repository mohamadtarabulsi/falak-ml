# SPDX-License-Identifier: SUL-1.0
"""Versioned metadata for the portable regression archive."""

from collections import abc
import dataclasses
from typing import Any

import pandas as pd

from falak_ml.forecast import _booster_archive, _frequencies
from falak_ml.forecast import _horizon_features as horizon_features
from falak_ml.forecast import _input_scales as input_scales
from falak_ml.forecast import _input_scales_io as input_scales_io
from falak_ml.forecast import _ragged
from falak_ml.forecast import _sklearn_archive
from falak_ml.forecast import _target_change
from falak_ml.forecast import columnar_spec
from falak_ml.forecast import pooled_features
from falak_ml.forecast._archive_layout import Layout
from falak_ml.forecast.fitted import FittedRegression, _training_leads
from falak_ml.forecast.panel import _RESERVED, _calendar
from falak_ml.forecast.pooled_lags import lag_regression
from falak_ml.forecast.regression import _Regression, regression
from falak_ml.forecast.training_budget import TrainingBudget

_VERSION = 1
_VERSION_FIELDS = {
    _VERSION: "",
    2: "tree_sizes average ",
    3: "tree_sizes average booster ",
    4: "learner sizes ",
}
_OPTIONAL = {"changes", "compact", "scaled_inputs", "splits"}
_MAX_LEAD = 1_000_000


def _statistics(config: columnar_spec.Features) -> dict:
    """Separates named statistics, unless they are the default, and levels."""
    names = tuple(key for key in config.fixed if not key.startswith("q"))
    levels = [float(k[1:]) for k in config.fixed if k.startswith("q")]
    defaults = names == ("mean", "std") and config.prefix in ((), ("mean",))
    return dict(
        statistics=None if defaults else names, quantiles=levels or None
    )


def _lag_description(config: columnar_spec.Features) -> dict:
    """Stores the public options behind one set of pooled lag features."""
    return dict(
        lags=config.lags,
        rolling=[w.length for w in config.windows if w.period == 1],
        seasonal=[(w.period, w.length) for w in config.windows if w.period > 1],
        expanding=bool(config.prefix),
        ewm=config.ewm,
        **_statistics(config),
        offset=config.offset,
    )


def _description(model: _Regression) -> dict:
    """Stores arguments to validated constructors, never Python callables."""
    common = dict(
        strategy=model.strategy, calendar=model.calendar, scale=model.scale
    )
    if model.scale_inputs is not None:
        common["scale_inputs"] = model.scale_inputs
    if model.training_budget is not None:
        common["training_budget"] = dataclasses.asdict(model.training_budget)
    spec = model.spec
    if isinstance(spec, pooled_features.Features):
        return dict(
            common, kind="lag_regression", **_lag_description(spec.config)
        )
    if spec.transforms:
        raise ValueError("Cannot save custom callable transforms")
    return dict(
        common,
        kind="regression",
        lags=spec.lags,
        windows=spec.windows,
        ewm=spec.ewm,
    )


def describe(fitted: FittedRegression) -> dict:
    """Records only the metadata needed for forecasting and state updates."""
    # pylint: disable=protected-access
    compact = fitted.retained_history < fitted._model.spec.width
    leads = fitted._leads
    dense = isinstance(leads, range) and leads.start == 1
    schema = dataclasses.asdict(input_scales.supplied(fitted._schema))
    if not schema["known_by_horizon"]:
        del schema["known_by_horizon"]
    scaled = input_scales.selected(fitted._schema)
    step = fitted._model.change_step
    # Without earlier changes as inputs, it is a model of version 0.7.0.
    old = step == 1 and not fitted._model.estimator.pairs
    return {
        "version": _VERSION,
        **({"compact": True} if compact else {}),
        **({"scaled_inputs": scaled} if scaled else {}),
        **({"changes": True if old else step} if step else {}),
        "model": _description(fitted._model),
        "schema": schema,
        "ids": fitted._ids,
        "reserved": sorted(fitted._reserved),
        "horizon": leads[-1] if dense else tuple(leads),
        "counts": fitted.training_rows,
        "origin_ns": fitted.origin.value,
    }


def _fields(data: dict, names: str) -> None:
    """Rejects unexpected fields even for supported archive versions."""
    if not isinstance(data, dict) or set(data) != set(names.split()):
        raise ValueError(f"Expected archive fields {names}")


def _sequence(values: Any) -> tuple:
    """Checks list type before converting JSON arrays to immutable tuples."""
    if not isinstance(values, list):
        raise ValueError("Expected a JSON array")
    return tuple(values)


def _ids(values: list) -> tuple[str, ...]:
    """Checks the canonical ID ordering used by prediction and transfer."""
    keys = _sequence(values)
    valid = all(
        isinstance(i, str) and i and i.isprintable() and i == i.strip()
        for i in keys
    )
    if not valid or tuple(sorted(set(keys))) != keys:
        raise ValueError("Expected sorted, distinct series IDs")
    return keys


def _integer(value: Any) -> bool:
    """Checks an integer in a JSON document, excluding booleans."""
    return isinstance(value, int) and not isinstance(value, bool)


def _vocabulary(values: list) -> _ragged.Vocabulary:
    """Checks sorted levels with uniform string or integer labels."""
    result = []
    for item in _sequence(values):
        name, levels = _sequence(item)
        levels = _sequence(levels)
        if (
            not levels
            or not (
                all(isinstance(v, str) and v.strip() for v in levels)
                or all(_integer(v) for v in levels)
            )
            or tuple(sorted(set(levels))) != levels
        ):
            raise ValueError("Invalid category levels")
        result.append((name, levels))
    return tuple(result)


def _selection(data: list) -> horizon_features.Selection:
    """Decodes pairs without accepting duplicate or noninteger leads."""
    result = {}
    for entry in _sequence(data):
        pair = _sequence(entry)
        if len(pair) != 2 or not _integer(pair[0]) or pair[0] in result:
            raise ValueError("Invalid lead selection")
        result[pair[0]] = _sequence(pair[1])
    return result


def _schema(
    data: dict, origin: pd.Timestamp, leads: abc.Sequence[int], strategy: str
) -> _ragged.Schema:
    """Validates feature names and the timestamp's frequency alignment."""
    selection = {}
    if isinstance(data, dict) and "known_by_horizon" in data:
        data = data.copy()
        selection = _selection(data.pop("known_by_horizon"))
    _fields(data, "freq known static past vocabulary")
    freq = data["freq"]
    if not isinstance(freq, str) or (
        len(freq) > 128 and not freq.startswith(_frequencies.PREFIX)
    ):
        raise ValueError("Invalid frequency")
    _calendar(origin, 1, freq)
    schema = _ragged.Schema(
        freq,
        _sequence(data["known"]),
        _sequence(data["static"]),
        _sequence(data["past"]),
        _vocabulary(data["vocabulary"]),
    )
    names = schema.known + schema.static + schema.past
    names += tuple(name for name, _ in schema.vocabulary)
    if any(
        not isinstance(name, str)
        or not name.strip()
        or name in _RESERVED
        or name.endswith("_at")
        for name in names
    ) or len(names) != len(set(names)):
        raise ValueError("Invalid covariate names")
    return dataclasses.replace(
        schema,
        known_by_horizon=horizon_features.normalize(
            selection, schema.known, leads, strategy
        ),
    )


def _model(data: dict) -> _Regression:
    """Restricts feature types to the two built-in specifications."""
    common = "kind lags strategy calendar scale ewm "
    if not isinstance(data, dict):
        raise ValueError("Invalid regression specification")
    common += "scale_inputs " * ("scale_inputs" in data)
    common += "training_budget " * ("training_budget" in data)
    if data.get("kind") == "regression":
        _fields(data, common + "windows")
        for key in ("lags", "windows", "ewm"):
            _sequence(data[key])
        factory = regression
    elif data.get("kind") == "lag_regression":
        _fields(
            data,
            common + "rolling seasonal expanding statistics quantiles offset",
        )
        factory = lag_regression
    else:
        raise ValueError("Unsupported regression specification")
    options = {key: value for key, value in data.items() if key != "kind"}
    if "training_budget" in options:
        options["training_budget"] = TrainingBudget(
            **options["training_budget"]
        )
    return factory(**options)


def _version(data: dict) -> int:
    """Checks the format version and its exact set of fields."""
    if not isinstance(data, dict):
        raise ValueError("Unsupported regression archive")
    version = data.get("version")
    fields = "version model schema ids reserved horizon counts origin_ns "
    fields += _VERSION_FIELDS.get(version, "") if _integer(version) else ""
    fields += " ".join(sorted(_OPTIONAL & data.keys()))
    _fields(data, fields)
    if not _integer(version) or version not in _VERSION_FIELDS:
        raise ValueError("Unsupported regression archive version")
    return version


def _origin(value: Any) -> pd.Timestamp:
    """Decodes the last training date from nanoseconds."""
    if not _integer(value):
        raise ValueError("Invalid origin")
    origin = pd.Timestamp(value, unit="ns")
    if pd.isna(origin):
        raise ValueError("Invalid origin")
    return origin


def _positive(values: list, count: int, error: str) -> tuple[int, ...]:
    """Checks one positive integer for each fitted estimator."""
    sizes = _sequence(values)
    if len(sizes) != count or any(not _integer(n) or n <= 0 for n in sizes):
        raise ValueError(error)
    return sizes


def _tree_options(data: dict, sizes: tuple[int, ...]) -> dict:
    """Bounds the memory for the nodes of all trees."""
    average, splits = data["average"], data.get("splits")
    count = sum(sizes)
    if not isinstance(average, bool):
        raise ValueError("Invalid tree aggregation")
    if splits is None:
        # Each node takes three doubles.
        valid = "splits" not in data and count <= 512 * 1024**2 // 24
    else:
        valid = average and _integer(splits) and 0 <= splits < count
        valid = valid and count <= 512 * 1024**2 // 7
    if not valid:
        raise ValueError("Invalid tree ensemble parameters")
    return {"tree_sizes": sizes, "average": average, "splits": splits}


def _learner(
    data: dict, version: int, counts: tuple[int, ...]
) -> tuple[Any, dict]:
    """Restores the estimator's settings and the sizes of its arrays."""
    if "splits" in data and version not in (2, 3):
        raise ValueError("Unexpected tree splits")
    if version == _VERSION:
        return None, {}
    if version == 4:
        estimator, sizes = _sklearn_archive.parse(
            data["learner"], data["sizes"], counts
        )
        return estimator, {"sizes": sizes}
    error = "Invalid tree ensemble parameters"
    sizes = _positive(data["tree_sizes"], len(counts), error)
    result = _tree_options(data, sizes)
    if version == 2:
        return None, result
    if result["average"] or max(sizes) > 256 * 511 or sum(sizes) > 2_000_000:
        raise ValueError("Invalid boosted tree sizes or aggregation")
    estimator = _booster_archive.restore(data["booster"])
    return estimator, result | {"engine": data["booster"]["family"]}


def _switches(data: dict, model: _Regression) -> dict[str, Any]:
    """Checks the options that an archive holds only when they are on."""
    if "compact" in data and (
        data["compact"] is not True or model.spec.width <= 1
    ):
        raise ValueError("Invalid compact history")
    changes = data.get("changes", 0)
    # Version 0.7.0 knew only changes from the last value and wrote true.
    if type(changes) not in (bool, int) or (
        "changes" in data and not _target_change.supported(model, changes)
    ):
        raise ValueError("Invalid target of the model")
    return {
        "changes": (int(changes), changes is not True) if changes else None,
        "compact": "compact" in data,
    }


def parse(data: dict) -> Layout:
    """Validates the manifest before accessing any numerical array."""
    version = _version(data)
    origin = _origin(data["origin_ns"])
    model = _model(data["model"])
    switches = _switches(data, model)
    leads = _training_leads(data["horizon"], model.strategy)
    if leads[-1] > _MAX_LEAD:
        raise ValueError("Horizon exceeds archive limit")
    schema = input_scales_io.declare(
        _schema(data["schema"], origin, leads, model.strategy),
        _sequence(data.get("scaled_inputs", [])),
    )
    if model.strategy == "recursive" and schema.past and leads[-1] > 1:
        raise ValueError("Invalid recursive horizon with past covariates")
    expected = len(leads) if model.strategy == "direct" else 1
    counts = _positive(data["counts"], expected, "Invalid training counts")
    ids = _ids(data["ids"])
    if not ids:
        raise ValueError("Expected at least one series")
    estimator, options = _learner(data, version, counts)
    if estimator is not None:
        model = dataclasses.replace(model, estimator=estimator)
    return Layout(
        model,
        schema,
        ids,
        leads,
        counts,
        origin,
        frozenset(_ids(data["reserved"])),
        **switches,
        **options,
    )
