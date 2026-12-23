# SPDX-License-Identifier: SUL-1.0
"""Materialize Polars training rows for repeated estimator fits."""

from __future__ import annotations

from collections import abc
import dataclasses
from typing import Any, TYPE_CHECKING

from falak_ml.forecast import (
    _forest_steps,
    _polars_bands,
    _validation,
    lag_transforms as lt,
    learner_input,
    polars_design,
    polars_diagnostics,
    polars_group,
    polars_horizon,
    polars_options,
    polars_input,
    polars_replay,
    polars_retained,
    polars_state,
)
from falak_ml.forecast.data import _library
from falak_ml.forecast.polars_fitted import PolarsFitted

if TYPE_CHECKING:
    import polars as pl


@dataclasses.dataclass(frozen=True)
class PreparedPolars:
    """Training batches and prediction context for one fixed history."""

    _design: polars_design.Design
    _state: polars_state.State
    _batches: tuple[tuple[int, pl.DataFrame], ...]

    @property
    def differences(self) -> tuple[int, ...]:
        """Return the fixed or automatically selected sequence of lags."""
        return self._design.plan.targets.differences

    @property
    def feature_names(self) -> tuple[str, ...]:
        """Return estimator input names in design matrix order."""
        return self._design.feature_names

    @property
    def sample_weight(self) -> str | None:
        """Return the weight column name when weights were requested."""
        return self._design.sample_weight

    def iter_xy(self, *, as_numpy: bool = False) -> learner_input.Inputs:
        """Yield (lead, X, y, weights) per estimator, lead None for stacks."""
        return learner_input.polars_batches(
            self._batches,
            self.feature_names,
            self._design.plan.strategy,
            self.sample_weight,
            as_numpy,
        )

    def frame_regressor(self, estimator: Any) -> Any:
        """Wrap a regressor to fit and predict with named Polars inputs."""
        return learner_input.named(estimator, self.feature_names, polars=True)

    def to_frame(self) -> pl.DataFrame:
        """Return keyed, released examples on the training scale.

        Each ds is the target date. Each origin is the first unobserved
        timestamp when the features were issued. Use feature_names for
        predictors, y for labels and sample_weight for the optional weight.
        Direct fits use separate batches per horizon, stacked fits use
        horizon as an input and recursive fits only train on lead one.
        """
        engine = _library("polars")
        rows = []
        columns = [name for name in self.feature_names if name != "horizon"]
        if self.sample_weight is not None:
            columns.append(self.sample_weight)
        for lead, train in self._batches:
            if "horizon" not in train.columns:
                train = train.with_columns(
                    horizon=engine.lit(lead, engine.Int64)
                )
            # The first target after an origin belongs to the origin's date.
            dates = train["ds"]
            if lead > 1 or self._design.plan.strategy == "stacked":
                dates = self._design.panel.dates[
                    train["step"] + train["horizon"] - 1
                ]
            rows.append(
                train.select(
                    "unique_id",
                    dates.alias("ds"),
                    engine.col("ds").alias("origin"),
                    "horizon",
                    "y",
                    *columns,
                )
            )
        return engine.concat(rows)

    def fitted_values(
        self,
        model: PolarsFitted,
        *,
        steps: int = 1,
        horizon: polars_horizon.Horizon = None,
        levels: abc.Sequence[float] | None = None,
    ) -> pl.DataFrame:
        """Replay training predictions from a model fitted on these batches.

        Uses the frozen estimators, original training transformations and
        retention limit. Set steps for recursive multi-step replay.
        Set horizon to select leads and levels for Gaussian residual bands.
        This method requires the original, unmodified fit from this object.
        """
        # pylint: disable=protected-access
        plan = self._design.plan
        if (
            not isinstance(model, PolarsFitted)
            or model._plan is not plan
            or model._state.features is not self._state.features
        ):
            raise ValueError("Expected a model fitted on this preparation")
        history = polars_retained.history(
            plan, self._design.panel, self._state.origin
        )
        count = _validation.positive(steps, "steps")
        if count > 1:
            if plan.strategy != "recursive":
                raise ValueError("steps > 1 requires a recursive model")
            rows = polars_replay.extend(
                self._design,
                self._state,
                history,
                self._batches[0][1],
                model,
                count,
            )
        else:
            rows = []
            for lead, train in self._batches:
                features = train.select(self.feature_names).to_numpy()
                for name, fitted in model.estimators.items():
                    rows.append(
                        polars_diagnostics.collect(
                            train,
                            lead,
                            name,
                            _forest_steps.predict(
                                fitted[lead], features.copy()
                            ),
                            stacked=plan.strategy == "stacked",
                        )
                    )
        values = polars_diagnostics.restore(
            rows, history, plan, self._state.inverse
        )
        retained = polars_retained.diagnostics(values, model.keep_last_n)
        selected = _polars_bands.select(retained, plan, horizon, steps=count)
        return _polars_bands.gaussian(selected, levels)

    def fit(
        self,
        models: polars_options.Models | None = None,
        *,
        fitted: bool = False,
        keep_last_n: int | None = None,
        fit_kwargs: polars_options.FitOptions | None = None,
    ) -> PolarsFitted:
        """Clone and fit named regressors using the cached training batches.

        Pass the same models and per-model fit options as fit_polars.
        Set fitted=True to retain original-scale training diagnostics.
        keep_last_n limits retained history and fitted dates per series
        after fitting, without shrinking the reusable training batches.
        """
        lineup = polars_options.resolve_models(models)
        design = dataclasses.replace(
            self._design,
            models=lineup,
            fit_kwargs=polars_options.fit_options(lineup, fit_kwargs),
        )
        return design.train(
            self._state, self._batches, retain=fitted, keep_last_n=keep_last_n
        )


def preprocess_polars(
    data: polars_input.Source,
    *,
    horizon: int | abc.Sequence[int],
    max_history: int | None = None,
    freq: str | int = "D",
    known: abc.Sequence[str] = (),
    date_features: abc.Sequence[str] = (),
    date_encoding: str = "raw",
    date_timezone: str = "UTC",
    known_by_horizon: abc.Mapping[int, abc.Sequence[str]] | None = None,
    past: abc.Sequence[str] = (),
    static: abc.Sequence[str] = (),
    strategy: str = "direct",
    lags: abc.Sequence[int] = (1, 7),
    lag_transforms: lt.Requests | None = None,
    group_lag_transforms: polars_group.Requests | None = None,
    groupby: abc.Sequence[str] = (),
    time_agg: str | None = "sum",
    expanding: bool = False,
    ewm: float | None = None,
    rolling: abc.Sequence[int] = (),
    seasonal: abc.Sequence[tuple[int, int]] = (),
    statistics: abc.Sequence[str] | None = None,
    quantiles: abc.Sequence[float] | None = None,
    offset: int = 1,
    differences: int | abc.Sequence[int] | str = (),
    log1p: bool = False,
    scale: str | bool = False,
    boxcox: bool = False,
    season_length: int | None = None,
    global_transformer: Any = None,
    target_transforms: abc.Sequence[Any] | None = None,
    freeze_scale: bool = False,
    sample_weight: str | None = None,
) -> PreparedPolars:
    """Cache release-checked training examples for repeated fits.

    Use the same panel, lag, horizon, weighting and transform settings as
    fit_polars. This materializes all eligible batches in memory at the
    next origin. For historical evaluation use polars_cv so every fold
    computes its own transformations and release cutoff.
    """
    design = polars_design.prepare(
        data,
        None,
        horizon,
        freq,
        known,
        past,
        static,
        strategy,
        lags,
        lag_transforms,
        group_lag_transforms,
        groupby,
        time_agg,
        expanding,
        ewm,
        rolling,
        seasonal,
        statistics,
        quantiles,
        offset,
        max_history,
        differences,
        log1p,
        scale,
        boxcox=boxcox,
        season_length=season_length,
        global_transformer=global_transformer,
        target_transforms=target_transforms,
        freeze_scale=freeze_scale,
        date_features=date_features,
        date_encoding=date_encoding,
        date_timezone=date_timezone,
        known_by_horizon=known_by_horizon,
        sample_weight=sample_weight,
        reuse=False,
    )
    design = design.resolve(design.panel.count)
    state, batches = design.inputs(design.panel.count)
    return PreparedPolars(design, state, tuple(batches))
