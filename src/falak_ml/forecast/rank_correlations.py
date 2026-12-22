# SPDX-License-Identifier: SUL-1.0
"""Score how well forecasts order many series on each date."""

import dataclasses
import numbers

import numpy as np
import pandas as pd
from scipy import stats

from falak_ml.forecast import loss_tests

_GROUPS = ["model", "horizon", "origin"]
_COLUMNS = {*_GROUPS, "unique_id", "ds", "reference", "prediction", "actual"}
_FEWEST = 8


@dataclasses.dataclass(frozen=True, eq=False)
class RankCorrelation:
    """Rank correlations between forecasts and outcomes across series.

    Attributes:
        daily: One correlation per model, lead and forecast date, with the
            number of series it covers. It is missing where every series
            has the same forecast or the same outcome.
        summary: Per model and lead, the average correlation with its
            confidence limits, the standard deviation between dates, the
            share of dates above zero and p-values. Limits and p-values are
            missing when there are too few dates.
    """

    daily: pd.DataFrame
    summary: pd.DataFrame


def _changes(frame: pd.DataFrame, target: str) -> pd.DataFrame:
    """Measures forecasts and outcomes from the last released value."""
    values = frame[["prediction", "actual"]].astype(float)
    if target == "level":
        base = frame["reference"].astype(float)
        if not (base != 0).all():
            raise ValueError("A reference of zero has no relative change")
        # Ranking prices would reward knowing which stocks cost the most.
        values = values.sub(base, axis=0).div(base.abs(), axis=0)
    elif target != "change":
        raise ValueError('Expected target to be "level" or "change"')
    if not np.isfinite(values).all(axis=None):
        raise ValueError("Forecasts and outcomes must be finite")
    return values


def _daily(frame: pd.DataFrame, target: str) -> pd.DataFrame:
    """Correlates the two orderings on every forecast date."""
    keys = [frame[name] for name in _GROUPS]
    ranks = _changes(frame, target).groupby(keys, observed=True).rank()
    ranks -= ranks.groupby(keys, observed=True).transform("mean")
    products = pd.DataFrame(
        {
            "joint": ranks["prediction"] * ranks["actual"],
            "left": ranks["prediction"] ** 2,
            "right": ranks["actual"] ** 2,
            "ds": frame["ds"],
        }
    )
    dates = products.groupby(keys, observed=True).agg(
        ds=("ds", "max"),
        n_series=("ds", "size"),
        joint=("joint", "sum"),
        left=("left", "sum"),
        right=("right", "sum"),
    )
    if (dates["n_series"] < 3).any():
        raise ValueError("Expected at least three series on every date")
    scale = np.sqrt(dates.pop("left") * dates.pop("right"))
    dates["correlation"] = dates.pop("joint") / scale.where(scale > 0)
    return dates.reset_index()


def _summary(dates: pd.DataFrame, confidence: float) -> dict[str, float]:
    """Tests one average correlation while allowing for overlap."""
    dates = dates.dropna(subset="correlation").sort_values("origin")
    values = dates["correlation"].to_numpy()
    result = {
        "n_origins": len(values),
        "correlation": values.mean() if len(values) else np.nan,
        "lower": np.nan,
        "upper": np.nan,
        "deviation": values.std(ddof=1) if len(values) > 1 else np.nan,
        "positive": (values > 0).mean() if len(values) else np.nan,
        "p_value": np.nan,
    }
    if len(values) < _FEWEST or np.ptp(values) == 0:
        return result
    shared = loss_tests.overlap(dates["origin"], dates["ds"])
    if len(values) < 4 * (shared + 1):
        return result
    error, degrees = loss_tests.cosine_error(values, shared)
    margin = stats.t.ppf((1 + confidence) / 2, degrees) * error
    result.update(
        lower=values.mean() - margin,
        upper=values.mean() + margin,
        p_value=2 * stats.t.sf(abs(values.mean()) / error, degrees),
    )
    return result


def rank_correlation(
    frame: pd.DataFrame,
    *,
    target: str = "level",
    confidence: float = 0.95,
) -> RankCorrelation:
    """Measures whether higher forecasts had higher outcomes each date.

    A model that picks stocks only needs to order them. Each date gets the
    Spearman correlation between predicted and realized changes across
    series. Traders call its average the information coefficient.

    Args:
        frame: Rows from backtest, the backtest of run or a predictor's
            validation_predictions, with at least three series per date.
        target: "level" ranks changes relative to the last released value.
            Use "change" when the target is itself a change, such as a
            daily return.
        confidence: Level strictly between zero and one for the limits.

    Returns:
        Correlations by date and their averages by model and lead. The
        tests allow for overlapping forecasts, and p_holm also allows for
        the number of rows compared.

    Raises:
        ValueError: Missing columns, sampled forecasts, repeated rows, too
            few series or invalid options.
    """
    if (
        not isinstance(confidence, numbers.Real)
        or not 0 < float(confidence) < 1
    ):
        raise ValueError("Expected confidence strictly between zero and one")
    if not _COLUMNS.issubset(frame) or frame.empty:
        raise ValueError(f"Expected backtest rows with {sorted(_COLUMNS)}")
    if frame.duplicated([*_GROUPS, "unique_id"]).any():
        raise ValueError("Expected one point forecast per series and date")
    daily = _daily(frame, target)
    rows = [
        {
            "model": model,
            "horizon": horizon,
            **_summary(dates, float(confidence)),
        }
        for (model, horizon), dates in daily.groupby(
            ["model", "horizon"], observed=True
        )
    ]
    summary = pd.DataFrame(rows)
    tested = summary["p_value"].notna()
    summary["p_holm"] = np.nan
    if tested.any():
        summary.loc[tested, "p_holm"] = loss_tests.holm(
            summary.loc[tested, "p_value"].to_numpy()
        )
    return RankCorrelation(daily, summary)
