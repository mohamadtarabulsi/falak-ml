# SPDX-License-Identifier: SUL-1.0
"""Rank unusual outcomes under sampled forecasts and evaluate score curves."""

import dataclasses

import numpy as np
import pandas as pd
from scipy import stats
from sklearn import metrics

from falak_ml import _arrays
from falak_ml.forecast.anomalies import _cutoff, _Cutoff
from falak_ml.forecast.detection_metrics import _flags, _indexed
from falak_ml.forecast.distribution import _matrix, _models

_FAMILIES = ("gaussian", "laplace", "cauchy", "exponential", "gamma", "poisson")


def _positive(scale):
    if not np.all(np.isfinite(scale) & (scale > 0)):
        raise ValueError("Expected a positive, finite scale or rate")
    return scale


def _likelihood(family, values, actual, mean):
    """Fits one distribution per forecast, without using realized outcomes."""
    if actual.size == 0:
        return np.empty(0)
    if family == "gaussian":
        return stats.norm.logpdf(actual, mean, _positive(values.std(axis=1)))
    if family in ("laplace", "cauchy"):
        median = np.median(values, axis=1)
        if family == "laplace":
            scale = np.abs(values - median[:, None]).mean(axis=1)
            return stats.laplace.logpdf(actual, median, _positive(scale))
        scale = stats.iqr(values, axis=1) / 2
        return stats.cauchy.logpdf(actual, median, _positive(scale))
    if (actual < 0).any() or (values < 0).any():
        raise ValueError(f"Expected nonnegative draws and targets for {family}")
    if family == "poisson":
        if (values % 1).any() or (actual % 1).any():
            raise ValueError("Expected integer counts for poisson")
        return stats.poisson.logpmf(actual, mean)
    if family == "exponential":
        return stats.expon.logpdf(actual, scale=_positive(mean))
    if (actual == 0).any() or (values == 0).any():
        raise ValueError(
            "Expected strictly positive draws and targets for gamma"
        )
    scale = _positive(values.var(axis=1) / mean)
    return stats.gamma.logpdf(actual, _positive(mean / scale), scale=scale)


def sample_nll(
    samples: pd.DataFrame,
    *,
    family: str = "gaussian",
    as_of: _Cutoff | None = None,
) -> pd.DataFrame:
    """Scores each released observation under a fitted forecast distribution.

    Args:
        samples: Historical sample forecasts with model, unique_id, ds, origin,
            horizon, sample, prediction, actual and available_at.
        family: "gaussian", "laplace", "cauchy", "exponential", "gamma"
            or "poisson". Parameters are fitted separately to each set of
            forecast draws, before evaluating the observation.
        as_of: Optional exclusive cutoff for target publication.

    Returns:
        A backtest with sample mean prediction and anomaly_score equal to
        negative log probability mass for counts or negative log density
        for continuous outcomes. Larger values indicate greater surprise.

    Raises:
        ValueError: Invalid grid, insufficient draws, unsupported outcomes,
            degenerate scale or a nonfinite score.
    """
    cutoff = None if as_of is None else _cutoff(as_of)
    if not isinstance(family, str) or family not in _FAMILIES:
        raise ValueError("Unknown likelihood family")
    results = []
    for rows in _models(samples):
        if "sample" not in rows:
            raise ValueError("Likelihood scoring requires sample forecasts")
        dates, _, draws = _matrix(rows, history=True)
        if draws.shape[1] < 2:
            raise ValueError("Expected at least two forecast samples")
        if cutoff is not None:
            keep = dates["available_at"] < cutoff
            dates, draws = dates.loc[keep], draws[keep.to_numpy()]
        actual = _arrays.numeric(
            dates["actual"].to_numpy(), (len(dates),), "actual"
        )
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                mean = draws.mean(axis=1)
                scores = -_likelihood(family, draws, actual, mean)
        except FloatingPointError as error:
            raise ValueError("Likelihood outside numeric range") from error
        if not np.isfinite(scores).all():
            raise ValueError("No finite likelihood for the supplied outcome")
        results.append(
            dates.assign(
                prediction=mean,
                anomaly_score=scores,
                family=family,
            )
        )
    result = pd.concat(results, ignore_index=True)
    keys = ["unique_id", "ds"]
    if (
        samples[[*keys, "available_at"]]
        .drop_duplicates()
        .duplicated(keys)
        .any()
    ):
        raise ValueError("Conflicting release times for the same target")
    if result[[*keys, "actual"]].drop_duplicates().duplicated(keys).any():
        raise ValueError("Conflicting actuals for the same target")
    return result


@dataclasses.dataclass(frozen=True, eq=False)
class AnomalyCurves:
    """Pooled ranking metrics and threshold curves on labeled observations."""

    roc_auc: float
    average_precision: float
    roc: pd.DataFrame
    precision_recall: pd.DataFrame
    n_labeled: int
    n_scored: int
    coverage: float


def anomaly_curves(
    checks: pd.DataFrame, labels: pd.DataFrame, *, score: str = "anomaly_score"
) -> AnomalyCurves:
    """Evaluates a continuous anomaly score at all distinct thresholds.

    Args:
        checks: One row per checked unique_id and ds with a numeric score.
        labels: Boolean is_anomaly annotations keyed by unique_id and ds.
        score: Column where larger values indicate more unusual behavior.

    Returns:
        Area under the ROC curve, average precision, threshold tables and
        coverage. Abstentions reduce coverage and are omitted from the curves.
        Unlabeled checks and labels outside the checked grid are ignored.

    Raises:
        ValueError: Invalid keys, scores, labels or fewer than two classes.
    """
    if (
        not isinstance(checks, pd.DataFrame)
        or not isinstance(score, str)
        or score in ("is_anomaly", "unique_id", "ds")
        or score not in checks
    ):
        raise ValueError("Expected a numeric score column")
    decisions = _indexed(checks.assign(is_anomaly=True))[score]
    annotations = _indexed(labels)["is_anomaly"]
    _flags(annotations)
    truth = annotations.reindex(decisions.index)
    labeled = truth.notna()
    scored = decisions.notna()
    values = _arrays.numeric(
        decisions.loc[scored].to_numpy(), (int(scored.sum()),), score
    )
    actual = _flags(truth.loc[scored & labeled])
    values = values[labeled.loc[scored].to_numpy()]
    if not actual.any() or actual.all():
        raise ValueError(
            "Scored rows require both positive and negative labels"
        )
    false, true, thresholds = metrics.roc_curve(
        actual, values, drop_intermediate=False
    )
    precision, recall, cutoffs = metrics.precision_recall_curve(actual, values)
    return AnomalyCurves(
        roc_auc=float(metrics.roc_auc_score(actual, values)),
        average_precision=float(
            metrics.average_precision_score(actual, values)
        ),
        roc=pd.DataFrame({"threshold": thresholds, "fpr": false, "tpr": true}),
        precision_recall=pd.DataFrame(
            {
                "threshold": np.append(cutoffs, np.nan),
                "precision": precision,
                "recall": recall,
            }
        ),
        n_labeled=int(labeled.sum()),
        n_scored=len(actual),
        coverage=len(actual) / int(labeled.sum()),
    )
