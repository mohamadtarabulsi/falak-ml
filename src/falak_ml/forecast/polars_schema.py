# SPDX-License-Identifier: SUL-1.0
"""Store a Polars recipe as plain settings and rebuild via fit validators."""

import dataclasses
from typing import Any

from falak_ml.forecast import (
    _validation,
    columnar_spec,
    lag_transforms as lt,
    polars_dates,
    polars_group,
    polars_input,
    polars_state,
    polars_targets,
)
from falak_ml.forecast._transform_archive import _global, _scaler
from falak_ml.forecast.lag_plan import _ARITHMETIC
from falak_ml.forecast.persistence_schema import _fields, _sequence
from falak_ml.forecast.polars_design import _leads

_TRANSFORMS = {
    name: value
    for name, value in vars(lt).items()
    if not name.startswith("_")
    and isinstance(value, type)
    and issubclass(value, lt.Transform)
    and value is not lt.Transform
}
_OPERATORS = {op.__name__: op for op in _ARITHMETIC}
_MAX_FEATURES = 4096


def _expression(value: Any) -> Any:
    """Keep constructor parameters only, including nested lag expressions."""
    if isinstance(value, lt.Transform):
        return {
            "kind": type(value).__name__,
            "args": [
                _expression(getattr(value, item.name))
                for item in dataclasses.fields(value)
            ],
        }
    if callable(value):
        return {"operator": value.__name__}
    return value


def _requests(items: tuple) -> list:
    """Preserve lag and feature order without numeric object keys."""
    return [
        [lag, [_expression(expr) for expr in terms]] for lag, terms in items
    ]


def _shared(pools: tuple[polars_group.Pool, ...]) -> dict:
    """Keep single-plan files compatible and retain the order of all pools."""
    if len(pools) == 1 and not pools[0].partitions:
        pool = pools[0]
        return {
            "shared": _requests(pool.shared_requests),
            "groupby": pool.groups,
            "time_agg": pool.time_agg,
        }
    plans = [
        [
            _requests(p.shared_requests),
            None if p.local else p.groups,
            p.time_agg,
            *([p.partitions] if p.partitions else []),
        ]
        for p in pools
    ]
    return {
        "shared": {"plans": plans} if pools else [],
        "groupby": (),
        "time_agg": "sum",
    }


def describe(plan: polars_state.Plan) -> dict:
    """Save enough to regenerate lag columns with their exact names."""
    lags = plan.lags
    if lags.local.custom or any(p.shared.custom for p in lags.pools):
        raise ValueError("Cannot save PolarsWindow callbacks in an archive")
    spec = lags.local.spec
    stats = None
    if (spec.windows or spec.prefix) and (
        not spec.prefix or spec.fixed == spec.prefix
    ):
        stats = [name for name in spec.fixed if not name.startswith("q")]
    targets = {
        "differences": plan.targets.differences,
        "log1p": plan.targets.log1p,
        "scale": plan.targets.scale,
        "boxcox": plan.targets.boxcox,
    }
    if plan.targets.global_transformer is not None:
        targets["global_transformer"] = _global(plan.targets.global_transformer)
    if plan.targets.order:
        targets["order"] = plan.targets.order
    if not plan.targets.boxcox:
        targets.pop("boxcox")
    return {
        "lags": spec.lags,
        "rolling": [w.length for w in spec.windows if w.period == 1],
        "seasonal": [
            [w.period, w.length] for w in spec.windows if w.period > 1
        ],
        "expanding": bool(spec.prefix),
        "offset": spec.offset,
        "ewm": spec.ewm,
        "statistics": stats,
        "quantiles": [float(s[1:]) for s in spec.fixed if s.startswith("q")]
        or None,
        "local": _requests(lags.local_requests),
        **_shared(lags.pools),
        "known": plan.fields.known,
        **(
            {"dates": dataclasses.asdict(plan.dates)}
            if plan.dates.features
            else {}
        ),
        **(
            {"known_by_horizon": plan.known_by_horizon}
            if plan.known_by_horizon
            else {}
        ),
        "past": plan.fields.past,
        "static": plan.fields.static,
        "strategy": plan.strategy,
        "leads": list(plan.leads),
        "freq": plan.freq,
        "max_history": plan.max_history,
        "targets": targets,
    }


def _decode(value: Any, depth: int = 0) -> Any:
    """Limit construction to supported Falak expressions and arithmetic."""
    if depth > 32:
        raise ValueError("Too many nested lag expressions")
    if not isinstance(value, dict):
        return value
    if "operator" in value:
        _fields(value, "operator")
        return _OPERATORS[value["operator"]]
    _fields(value, "kind args")
    constructor = _TRANSFORMS[value["kind"]]
    args = _sequence(value["args"])
    if len(args) != len(dataclasses.fields(constructor)):
        raise ValueError("Incorrect transform arguments")
    return constructor(*(_decode(arg, depth + 1) for arg in args))


def _parse_requests(items: list) -> dict | None:
    """Check the mapping before the lag planner checks its expressions."""
    result = {}
    for pair in _sequence(items):
        lag, expressions = _sequence(pair)
        lag = _validation.positive(lag, "lag")
        if lag in result:
            raise ValueError("Duplicate transform lag")
        result[lag] = tuple(_decode(item) for item in _sequence(expressions))
    return result or None


def _lags(data: dict) -> polars_group.Features:
    """Apply the same window and composition checks used at fit time."""
    local = _parse_requests(data["local"])
    value = data["shared"]
    if isinstance(value, dict):
        _fields(value, "plans")
        shared = []
        for plan in _sequence(value["plans"]):
            items, keys, agg, *partitions = _sequence(plan)
            if len(partitions) > 1:
                raise ValueError("Unexpected partition fields")
            shared.append(
                polars_group.LagGroup(
                    _parse_requests(items),
                    groupby=None if keys is None else _sequence(keys),
                    partition_by=_sequence(partitions[0]) if partitions else (),
                    time_agg=agg,
                )
            )
    else:
        shared = _parse_requests(value)
    spec = columnar_spec.validate(
        data["lags"],
        data["rolling"],
        data["seasonal"],
        data["expanding"],
        data["ewm"],
        data["statistics"],
        data["quantiles"],
        data["offset"],
        has_transforms=bool(local or shared),
    )
    if len(spec.fixed) * len(spec.windows) > _MAX_FEATURES:
        raise ValueError("Too many window features in archive")
    return polars_group.build(
        spec, local, shared, data["groupby"], data["time_agg"]
    )


def parse(data: dict) -> tuple[polars_state.Plan, tuple[str, ...]]:
    """Validate plan dimensions and derive the estimator input layout."""
    if not isinstance(data, dict):
        raise ValueError("Expected an archived Polars plan")
    data = dict(data)
    dates = polars_dates.Dates()
    if "dates" in data:
        raw_dates = data.pop("dates")
        _fields(raw_dates, "features encoding timezone")
        dates = polars_dates.validate(data.get("freq"), **raw_dates)
    choices = {}
    for pair in _sequence(data.pop("known_by_horizon", [])):
        key, fields_for_lead = _sequence(pair)
        if key in choices:
            raise ValueError("Duplicate selection for lead")
        choices[key] = _sequence(fields_for_lead)
    _fields(
        data,
        "lags rolling seasonal expanding offset ewm statistics quantiles "
        "local shared groupby time_agg known past static strategy leads freq "
        "max_history targets",
    )
    lags = _lags(data)
    fields = polars_input.columns(
        data["known"],
        data["past"],
        data["static"],
        lags.names + dates.names,
        lags.groups,
    )
    strategy = data["strategy"]
    if strategy not in ("direct", "stacked", "recursive"):
        raise ValueError("Unknown prediction strategy")
    names = lags.names + fields.extra + fields.known + dates.names
    if strategy == "stacked":
        names += ("horizon",)
    leads = _leads(_sequence(data["leads"]))
    if leads[-1] > 100_000 or len(names) > _MAX_FEATURES:
        raise ValueError("Polars archive dimensions too large")
    history = data["max_history"]
    if history is not None:
        history = _validation.positive(history, "max_history")
    freq = data["freq"]
    if not isinstance(freq, str):
        freq = _validation.positive(freq, "freq")
    keys = "differences log1p scale"
    if isinstance(data["targets"], dict) and "boxcox" in data["targets"]:
        keys += " boxcox"
    raw = data["targets"]
    if isinstance(raw, dict) and "order" in raw:
        keys += " order"
        order = raw["order"]
        if (
            not isinstance(order, list)
            or not order
            or not all(isinstance(step, str) for step in order)
        ):
            raise ValueError("Invalid transform order")
    if isinstance(raw, dict) and "global_transformer" in raw:
        keys += " global_transformer"
        transformer = _scaler(raw["global_transformer"])
        if transformer is None:
            raise ValueError("Missing global target scaler")
        raw = dict(raw, global_transformer=transformer)
    _fields(raw, keys)
    targets = polars_targets.validate(**raw)
    return (
        polars_state.Plan(
            fields, lags, strategy, leads, freq, history, targets, dates=dates
        ).with_selection(choices),
        names,
    )
