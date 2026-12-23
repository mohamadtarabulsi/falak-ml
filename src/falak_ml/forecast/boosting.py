# SPDX-License-Identifier: SUL-1.0
"""Fits native tree boosters with a release-aware early stopping window."""

# Internal fit code reuses prepared batches and inference state.
# pylint: disable=protected-access

from collections import abc
import dataclasses
from typing import Any

import numpy as np
import pandas as pd

from falak_ml.forecast import _boosting_categories as categories
from falak_ml.forecast import _boosting_delays as delays
from falak_ml.forecast import _boosting_engines as engines
from falak_ml.forecast import _global_design as design
from falak_ml.forecast import _horizon_features as horizon_features
from falak_ml.forecast import _pooled
from falak_ml.forecast import _tree_devices
from falak_ml.forecast import _validation
from falak_ml.forecast.data import DataSource, read_data
from falak_ml.forecast.fitted import (
    FittedRegression,
    PreparedRegression,
    preprocess_regression,
)
from falak_ml.forecast.regression import _checked, _Regression, regression


@dataclasses.dataclass(frozen=True)
class BoostedRegression:
    """Keeps the fitted trees and the validation evidence used to stop them.

    Attributes:
        fitted: Reusable regression or group of delay-specific regressions.
        validation: Split sizes, cutoff, selected rounds and MAE by lead.
        validation_predictions: Rows used for early stopping in original units.
            Both tables are empty after a fit without validation.
    """

    fitted: FittedRegression | delays.Delayed
    validation: pd.DataFrame
    validation_predictions: pd.DataFrame

    def predict(
        self, horizon: int | None = None, *, future: DataSource | None = None
    ) -> pd.DataFrame:
        """Forecasts from the end of the panel at the selected tree count."""
        return self.fitted.predict(horizon, future=future)


@dataclasses.dataclass(frozen=True)
class _Split:
    """Holds the validation boundary and optional target publication times."""

    cutoff: pd.Timestamp
    releases: pd.Series | None
    issues: pd.Series | None = None

    def select(self, keys: pd.DataFrame, weights: np.ndarray | None):
        """Purges overlapping and unreleased training labels."""
        train = (keys["ds"] < self.cutoff).to_numpy(copy=True)
        valid = (keys["origin"] >= self.cutoff).to_numpy(copy=True)
        if self.releases is not None:
            index = pd.MultiIndex.from_frame(keys[["unique_id", "ds"]])
            train &= (self.releases.loc[index] < self.cutoff).to_numpy()
        if weights is not None:
            train &= weights > 0
            valid &= weights > 0
        for lead, indices in keys.groupby("horizon").indices.items():
            for label, mask in (("training", train), ("validation", valid)):
                if not mask[indices].any():
                    raise ValueError(
                        f"No positive-weight {label} examples for lead {lead}"
                    )
        return train, valid


def _rows(
    batch: _pooled.Batch,
    columns: engines.Columns,
    mask: np.ndarray,
    *,
    training: bool,
) -> engines.Rows:
    """Slices features, outcome and observation weights in the same order."""
    features = batch.design[mask]
    targets = batch.targets[mask]
    if training and (
        np.all(targets == targets[0]) or np.all(features == features[0])
    ):
        raise ValueError(
            "Boosting requires varying training inputs and targets"
        )
    return engines.Rows(
        columns.frame(features, training=training),
        targets,
        None if batch.weights is None else batch.weights[mask],
    )


def _report(
    keys: pd.DataFrame,
    output: pd.DataFrame,
    options: engines.Settings,
    cutoff: pd.Timestamp,
    rounds: int,
) -> list[dict]:
    """Reports each lead separately, even when leads share one estimator."""
    counts = keys["horizon"].value_counts()
    result = []
    for lead, rows in output.groupby("horizon"):
        error = np.abs(rows["prediction"] - rows["actual"])
        result.append(
            {
                "engine": options.engine,
                "cutoff": cutoff,
                "horizon": lead,
                "training_rows": counts[lead],
                "validation_rows": len(rows),
                "best_iteration": rounds,
                "validation_mae": np.average(
                    error, weights=rows.get("sample_weight")
                ),
            }
        )
    return result


def _fit(
    prepared: PreparedRegression, options: engines.Settings, split: _Split
) -> BoostedRegression:
    """Trains on eligible examples and keeps the latest released lag state."""
    schema = prepared._schema
    base = engines.Columns(
        prepared._groups[0].training.origins.shape[-1]
        + len(schema.past)
        + len(schema.static),
        tuple(len(levels) for _, levels in schema.vocabulary),
        options.engine,
    )
    learners = []
    counts = []
    reports = []
    results = []
    for batch in prepared._batches():
        keys = design.records(batch, prepared._groups, prepared._ids)
        if split.issues is not None:
            keys["origin"] = keys["origin"].map(split.issues)
        train, valid = split.select(keys, batch.weights)
        columns = base.with_dynamic(options.codec, schema, batch.design, train)
        learner = engines.fit(
            options,
            columns,
            _rows(batch, columns, train, training=True),
            _rows(batch, columns, valid, training=False),
        )
        output = keys.loc[valid].copy()
        output["prediction"] = _checked(learner, batch.design[valid])
        if batch.weights is not None:
            output["sample_weight"] = batch.weights[valid]
        results.append(output)
        reports.extend(
            _report(
                keys.loc[train], output, options, split.cutoff, learner.rounds
            )
        )
        learners.append(learner)
        counts.append(int(train.sum()))
    fitted = FittedRegression(
        prepared._model,
        options.codec.schema(schema),
        prepared._ids,
        prepared._leads,
        tuple(learners),
        tuple(counts),
        design.context(prepared._groups, prepared._model.spec),
        prepared._origin,
        prepared._reference.copy(),
    )
    return BoostedRegression(
        fitted,
        pd.DataFrame(reports),
        pd.concat(results, ignore_index=True),
    )


def _fit_delayed(
    cohorts: abc.Iterator[delays.Cohort],
    options: engines.Settings,
    issue: pd.Timestamp,
) -> BoostedRegression:
    """Shares each fitted model across IDs with the same release delay."""
    models = {}
    reports = []
    outputs = []
    for cohort in cohorts:
        split = _Split(cohort.cutoff, cohort.releases, cohort.issues())
        result = _fit(cohort.prepared, options, split)
        models[cohort.gap] = result.fitted.subset(cohort.members)
        for frame, parts in (
            (result.validation, reports),
            (result.validation_predictions, outputs),
        ):
            frame["bridge"] = cohort.gap
            frame["horizon"] -= cohort.gap
            parts.append(frame)
    return BoostedRegression(
        delays.Delayed(issue, models),
        pd.concat(reports, ignore_index=True),
        pd.concat(outputs, ignore_index=True),
    )


def _aligned(
    prepared: PreparedRegression,
    options: engines.Settings,
    source: pd.DataFrame,
    size: int,
) -> BoostedRegression:
    """Holds back the last dates of all series, or trains on every row."""
    if not size:
        # pylint: disable-next=import-outside-toplevel,cyclic-import
        from falak_ml.forecast import _boosting_rounds

        with _tree_devices.explained(options.engine):
            fitted = _boosting_rounds.refit(prepared, options, options.rounds)
        return BoostedRegression(fitted, pd.DataFrame(), pd.DataFrame())
    dates = max((group.training.dates for group in prepared._groups), key=len)
    if size >= len(dates):
        raise ValueError("validation_size must leave earlier training dates")
    releases = None
    if "available_at" in source:
        history = prepared._schema.history(source)
        releases = history.set_index(["unique_id", "ds"])["available_at"]
    return _fit(prepared, options, _Split(pd.Timestamp(dates[-size]), releases))


def fit_boosted_regression(
    data: DataSource,
    engine: str = "lightgbm",
    *,
    validation_size: int,
    model: _Regression | None = None,
    patience: int = 10,
    rounds: int = 200,
    depth: int = 6,
    learning_rate: float = 0.05,
    seed: int = 0,
    params: abc.Mapping[str, Any] | None = None,
    horizon: int | abc.Sequence[int] = 1,
    freq: str = "D",
    known: abc.Sequence[str] = (),
    known_by_horizon: horizon_features.Selection | None = None,
    static: abc.Sequence[str] = (),
    categorical: abc.Sequence[str] = (),
    categorical_known: abc.Sequence[str] = (),
    categorical_past: abc.Sequence[str] = (),
    past: abc.Sequence[str] = (),
    sample_weight: str | None = None,
    issue_at: str | pd.Timestamp | None = None,
    devices: int | str = 1,
    device: str | None = None,
) -> BoostedRegression:
    """Fits tree boosters with chronological validation and native categories.

    Training labels must predate the first validation origin and be released
    strictly before it. Validation uses rolling origins and released inputs.
    The selected tree count depends on validation MAE. Keep a later test
    period separate for final evaluation.

    Args:
        data: Regular observations with ds, y, optional unique_id and
            optional available_at. Without issue_at, all series end together
            and all targets must be released before the final issue.
        engine: One of lightgbm, xgboost or catboost. Install it separately.
        validation_size: Number of final calendar periods reserved. Every
            trained lead needs a validation origin and a recorded outcome.
            With 0, all rows train exactly the given number of rounds.
        model: Regression or lag_regression feature specification. Use
            scale=False to avoid learning target moments from validation.
            The named engine replaces the specification's estimator.
        patience: Stop after this many rounds without improved validation MAE.
        rounds: Maximum number of trees to fit.
        depth: Maximum tree depth, from 1 to 12.
        learning_rate: Boosting step size in (0, 1].
        seed: Nonnegative integer below 2**31.
        params: More training parameters by the names of the engine, such as
            {"num_leaves": 63, "min_data_in_leaf": 20}. They replace the
            defaults of Falak ML, depth and learning_rate included.
        horizon: Prediction length or ordered leads for direct or stacked fits.
        freq: Shared pandas calendar frequency.
        known: Target-date numeric variables with a known_at release time.
        known_by_horizon: Subsets of known for individual direct or stacked
            leads. Excluded variables do not require release at that lead.
        static: Numeric attributes constant within each ID.
        categorical: Static string or integer labels. Every level must occur
            in at least one positive-weight training example per estimator.
        categorical_known: Target-date labels released via known_at.
        categorical_past: Labels observed with the most recent target.
        past: Past-only numeric observations released with the target.
        sample_weight: Nonnegative weight column for fitting and validation.
            Zero-weight rows remain in lag history but are never scored.
        issue_at: Common issue date for series with publication delays or
            different end dates. Fits direct or stacked models from the
            released prefix of each series. The default strategy is direct
            with issue_at and recursive otherwise.
        devices: "all" or a number of NVIDIA GPUs for one model. XGBoost
            uses one GPU.
        device: cpu, cuda or auto, which uses a GPU if there is one.
            Defaults to cpu, or to auto if devices is not 1. A processor
            fit uses every processor.

    Returns:
        A forecaster, validation summary and rows used for early stopping.

    Raises:
        ImportError: If the selected engine is unavailable.
        RuntimeError: If the engine or the computer lacks GPU support.
        TypeError: For an unsupported model specification.
        ValueError: For invalid settings, unsuitable input or empty splits.
    """
    options = engines.Settings(
        engine,
        rounds,
        patience,
        depth,
        learning_rate,
        seed,
        devices=devices,
        device=device,
        params=params,
    )
    size = 0
    if validation_size != 0 or isinstance(validation_size, bool):
        size = _validation.positive(validation_size, "validation_size")
    if model is None:
        model = regression(
            scale=False,
            strategy="direct" if issue_at is not None else "recursive",
        )
    if not isinstance(model, _Regression):
        raise TypeError("Expected a regression or lag_regression specification")
    if model.scale and size:
        raise ValueError("Use scale=False to isolate validation targets")
    source = read_data(data)
    codec, source, known, past = categories.prepare(
        source, known, past, categorical_known, categorical_past, sample_weight
    )
    options = dataclasses.replace(options, codec=codec)
    fields = {
        "horizon": horizon,
        "freq": freq,
        "known": known,
        "known_by_horizon": known_by_horizon,
        "static": static,
        "categorical": categorical,
        "past": past,
        "sample_weight": sample_weight,
    }
    if issue_at is not None:
        issue = delays.timestamp(issue_at)
        cohorts = delays.cohorts(source, model, size, issue, **fields)
        return _fit_delayed(cohorts, options, issue)
    prepared = preprocess_regression(source, model, **fields)
    return _aligned(prepared, options, source, size)
