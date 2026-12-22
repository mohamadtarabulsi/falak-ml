# SPDX-License-Identifier: SUL-1.0
"""Plan order quantities and score complete demand windows."""

from collections import abc
import fractions

import numpy as np
import pandas as pd

from falak_ml.forecast import _score_grid
from falak_ml.forecast import ranking
from falak_ml.forecast import scoring
from falak_ml.forecast.anomalies import _cutoff, _Cutoff
from falak_ml.forecast.distribution import _matrix, _models
from falak_ml.forecast.scoring import _values

_Cost = float | abc.Mapping[str | int, float]
_WINDOW = ["model", "unique_id", "origin"]
_KEY = [*_WINDOW, "horizon"]
_COLUMNS = [*_KEY, "ds"]


def _policy(ids: pd.Series, shortage_cost: _Cost, surplus_cost: _Cost):
    """Computes a critical ratio once per series, keeping decimal ties exact."""
    policy = ids.drop_duplicates().to_frame().reset_index(drop=True)
    for name, value in (
        ("shortage_cost", shortage_cost),
        ("surplus_cost", surplus_cost),
    ):
        policy[name] = _score_grid.per_id(policy.unique_id, value, name)
        if (policy[name] <= 0).any():
            raise ValueError(f"Expected positive {name}")
    ratios = []
    for row in policy.itertuples():
        short = fractions.Fraction(str(row.shortage_cost))
        extra = fractions.Fraction(str(row.surplus_cost))
        ratios.append(short / (short + extra))
    policy["ratio"] = ratios
    policy["target_quantile"] = policy.ratio.map(float)
    if not policy.target_quantile.between(0, 1, inclusive="neither").all():
        raise ValueError("Cost ratio gives an unrepresentable quantile")
    return policy


def _distribution(frame: pd.DataFrame, policy: pd.DataFrame):
    """Selects one cost-optimal marginal estimate per date and series."""
    dates, levels, values = _matrix(frame, history=False)
    indices = {}
    for row in policy[policy.unique_id.isin(dates.unique_id)].itertuples():
        if "sample" in frame:
            rank = row.ratio * len(levels)
            indices[row.unique_id] = (rank.numerator - 1) // rank.denominator
        else:
            q = row.target_quantile
            matches = np.flatnonzero(
                np.abs(levels - q) <= 1e-12 * min(q, 1 - q)
            )
            if len(matches) != 1:
                raise ValueError(f"Expected one forecast at quantile {q}")
            indices[row.unique_id] = matches.item()
    if "sample" in frame:
        values = np.sort(values, axis=1)
    positions = dates.unique_id.map(indices).to_numpy(dtype=int)
    return dates.assign(quantity=values[np.arange(len(values)), positions])


def inventory_plan(
    frame: pd.DataFrame,
    *,
    shortage_cost: _Cost = 1.0,
    surplus_cost: _Cost = 1.0,
) -> pd.DataFrame:
    """Plans independent, nonnegative order quantities for each target date.

    Args:
        frame: Future or historical point, quantile or sample forecasts.
            Only forecast keys, predictions and any train_end are used.
        shortage_cost: Positive loss per unfilled unit, scalar or by ID.
        surplus_cost: Positive loss per leftover unit, scalar or by ID.

    Returns:
        Forecast keys, costs, target_quantile and quantity. Point forecasts
        supply the quantity directly. Distributions use the critical ratio
        shortage_cost / (shortage_cost + surplus_cost), taking the lower
        minimizer of empirical loss for ties. Quantities are clipped at zero.

    Raises:
        ValueError: Invalid costs, forecasts or missing requested quantiles.
    """
    if (
        not isinstance(frame, pd.DataFrame)
        or not frame.columns.is_unique
        or frame.empty
        or not {*_COLUMNS, "prediction"}.issubset(frame)
        or "fold_origin" in frame
    ):
        raise ValueError("Expected a nonempty forecast frame")
    labels = [name for name in ("sample", "quantile") if name in frame]
    data = frame[[*_COLUMNS, "prediction", *labels]].reset_index(drop=True)
    data.attrs.clear()
    scoring.check_times(
        data[_COLUMNS].drop_duplicates().assign(prediction=0.0), history=False
    )
    ranking.check_training_time(frame)
    policy = _policy(data.unique_id, shortage_cost, surplus_cost)
    if labels:
        plans = pd.concat(
            [_distribution(part, policy) for part in _models(data)],
            ignore_index=True,
        )
    else:
        scoring.check_times(data, history=False)
        plans = data[_COLUMNS].assign(quantity=_values(data, "prediction"))
    plans = plans.sort_values(_KEY, ignore_index=True)
    grouped = plans.groupby(_WINDOW, observed=True)
    if (plans.horizon != grouped.cumcount() + 1).any() or (
        plans.ds <= grouped.ds.shift()
    ).any():
        raise ValueError(
            "Expected ordered dates and consecutive leads from one"
        )
    plans["quantity"] = plans.quantity.clip(lower=0)
    return plans.merge(
        policy.drop(columns="ratio"), on="unique_id", validate="many_to_one"
    )


def _observations(frame, shortage_cost, surplus_cost, cutoff):
    """Excludes unfinished windows before reading any realized demand."""
    plan = inventory_plan(
        frame, shortage_cost=shortage_cost, surplus_cost=surplus_cost
    )
    if cutoff is not None:
        last = frame.groupby(_WINDOW, observed=True).available_at.transform(
            "max"
        )
        frame = frame.loc[last < cutoff]
    labels = frame[[*_KEY, "available_at"]].copy()
    labels["actual"] = _values(frame, "actual")
    if (labels.actual < 0).any():
        raise ValueError("Expected nonnegative demand")
    return plan.merge(labels.drop_duplicates(), on=_KEY, validate="one_to_one")


def _windows(rows, baseline):
    """Keeps per-period losses separate from cumulative stock diagnostics."""
    rows = rows.sort_values(_KEY, ignore_index=True)
    error = rows.actual - rows.quantity
    rows["shortage"] = error.clip(lower=0)
    rows["surplus"] = (-error).clip(lower=0)
    rows["miss"] = error > 0
    rows["cost"] = (
        rows.shortage * rows.shortage_cost + rows.surplus * rows.surplus_cost
    )
    rows["cfe"] = error.groupby(
        [rows[k] for k in _WINDOW], observed=True
    ).cumsum()
    rows["stock"] = (-rows.cfe).clip(lower=0)
    rows["backlog"] = rows.cfe.clip(lower=0)
    windows = rows.groupby(_WINDOW, observed=True, as_index=False).agg(
        priority=("priority", "first"),
        periods=("horizon", "size"),
        demand=("actual", "sum"),
        shortage=("shortage", "sum"),
        surplus=("surplus", "sum"),
        cost=("cost", "sum"),
        misses=("miss", "sum"),
        cfe=("cfe", "last"),
        stock=("stock", "sum"),
        backlog=("backlog", "sum"),
    )
    if not np.isfinite(windows.drop(columns=_WINDOW).to_numpy()).all():
        raise ValueError("Inventory totals exceed numeric range")
    if baseline is None:
        return windows
    if not isinstance(baseline, str) or baseline not in set(windows.model):
        raise ValueError("Expected a model name for baseline")
    keys = ["unique_id", "origin"]
    costs = windows.loc[windows.model == baseline, [*keys, "cost"]]
    return windows.merge(
        costs.rename(columns={"cost": "benchmark"}),
        on=keys,
        validate="many_to_one",
    )


def _score(group):
    """Weights each completed window once, including staggered origins."""
    weights = group.priority.to_numpy(dtype=np.longdouble)

    def mean(values):
        return np.average(values, weights=weights)

    demand = mean(group.demand)
    periods = mean(group.periods)
    result = {
        "windows": len(group),
        "periods": int(group.periods.sum()),
        "cost": mean(group.cost),
        "shortage": mean(group.shortage),
        "surplus": mean(group.surplus),
        "fill_rate": 1 - mean(group.shortage) / demand if demand else np.nan,
        "stockout_rate": mean(group.misses) / periods,
        "cfe": mean(group.cfe),
        "pis": mean(group.stock - group.backlog),
        "mean_on_hand": mean(group.stock) / periods,
        "mean_backlog": mean(group.backlog) / periods,
    }
    if "benchmark" in group:
        base = mean(group.benchmark)
        result.update(
            relative_cost=result["cost"] / base if base else np.nan,
            win_rate=mean(group.cost < group.benchmark),
            tie_rate=mean(group.cost == group.benchmark),
        )
    for key, value in result.items():
        if abs(value) > np.finfo(float).max:
            raise ValueError("Inventory score exceeds numeric range")
        if isinstance(value, np.floating):
            result[key] = float(value)
    return result


def inventory_scores(
    frame: pd.DataFrame,
    *others: pd.DataFrame,
    shortage_cost: _Cost = 1.0,
    surplus_cost: _Cost = 1.0,
    series_weight: abc.Mapping[str | int, float] | None = None,
    by: abc.Sequence[str] = (),
    as_of: _Cutoff | None = None,
    baseline: str | None = None,
) -> pd.DataFrame:
    """Evaluates order policies against released demand on matched windows.

    Args:
        frame: Historical forecasts with actual and available_at.
        *others: Additional models on identical series, origins and leads.
        shortage_cost: Positive cost per missing unit, scalar or by ID.
        surplus_cost: Positive cost per extra unit, scalar or by ID.
        series_weight: Nonnegative priority per series for each window.
        by: Additional grouping keys from unique_id and origin.
        as_of: Only include windows fully released before this UTC timestamp.
        baseline: Optional model for paired cost comparisons.

    Returns:
        Per-model mean total cost, shortage, surplus, demand fill rate and
        fraction of stockout periods under independent orders. For comparison,
        cfe, pis, mean_on_hand and mean_backlog carry balances through each
        window from zero. Counts exclude zero priorities. Undefined ratios
        are NaN. Win and tie rates compare total cost per window.

    Raises:
        ValueError: Invalid costs, schedules, demand or empty evaluation set.
    """
    frames, weights = _score_grid.prepare(
        (frame, *others), series_weight, None, None
    )
    cutoff = None if as_of is None else _cutoff(as_of)
    parts = [
        _observations(data, shortage_cost, surplus_cost, cutoff)
        for data in frames
    ]
    rows = _score_grid.paired(pd.concat(parts, ignore_index=True), weights)
    if rows.empty:
        raise ValueError("No complete published windows with positive weight")
    if isinstance(by, abc.Sequence) and "horizon" in by:
        raise ValueError("Group complete windows only by unique_id and origin")
    return _score_grid.summarize(_windows(rows, baseline), by, _score)
