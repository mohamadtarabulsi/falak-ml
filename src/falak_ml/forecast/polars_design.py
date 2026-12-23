# SPDX-License-Identifier: SUL-1.0
"""Build release-aware training and forecast matrices in Polars."""

from __future__ import annotations

from collections import abc
import dataclasses
from typing import Any, TYPE_CHECKING

from falak_ml.forecast import (
    _forest_steps,
    _horizon_features,
    _polars_batches,
    _polars_starts,
    _pooled,
    _validation,
    polars_alignment,
    _polars_complete,
    columnar_spec,
    lag_transforms as lt,
    polars_diagnostics,
    polars_dates,
    polars_group,
    polars_options,
    polars_retained,
    polars_state,
    polars_input,
    polars_targets,
)
from falak_ml.forecast.polars_fitted import PolarsFitted
from falak_ml.forecast.polars_options import normalize_leads as _leads
from falak_ml.forecast.data import _library

if TYPE_CHECKING:
    import polars as pl


@dataclasses.dataclass(frozen=True)
class Design:
    """Release-checked origin features shared across fits and horizons."""

    panel: polars_input.Panel
    features: polars_alignment.FeatureTable | None
    names: tuple[str, ...]
    plan: polars_state.Plan
    models: polars_options.Models
    sample_weight: str | None = None
    fit_kwargs: polars_options.FitOptions = dataclasses.field(
        default_factory=dict
    )
    automatic: int | None = None
    calendar: pl.DataFrame | None = None

    def resolve(self, origin: int) -> Design:
        """Fit pooled transforms or select differences at a training cutoff."""
        targets = self.plan.targets
        if self.automatic is None and targets.global_transformer is None:
            return self
        history = polars_retained.history(self.plan, self.panel, origin)
        if self.automatic is not None:
            lags = targets.select(history, origin, self.automatic)
            targets = dataclasses.replace(targets, differences=lags)
        else:
            targets = targets.fit_global(history, origin)
        plan = dataclasses.replace(self.plan, targets=targets)
        return dataclasses.replace(self, plan=plan, automatic=None)

    def started(
        self, origin: int, previous: PolarsFitted | None = None
    ) -> Design:
        """Leave out late series without the inputs for a forecast at origin."""
        # Skipped refits must use the exact fitted transformations.
        plan, stats = self.plan, None
        if previous is not None:
            # pylint: disable-next=protected-access
            plan, stats = previous._plan, previous.frozen_scale
        features = self.features
        if features is None:
            history = polars_retained.history(plan, self.panel, origin)
            if plan.targets.active:
                history = _polars_starts.enough(plan.targets, history, stats)
                history = plan.transform(history, origin, stats)[0]
            columns = [*plan.history, "step", "release"]
            features = plan.features(history.select(columns), origin)
        return _polars_starts.ready(self, origin, features)

    def at(
        self,
        origin: int,
        previous: PolarsFitted | None,
        *,
        partial: bool = False,
    ) -> PolarsFitted:
        """Advance all predictors, refitting only on selected origins."""
        if previous is None:
            return self.fit(origin, partial=partial)
        design = self.started(origin, previous) if partial else self
        current = polars_state.state(
            # Skipped refits must use the exact fitted transformations.
            previous._plan,  # pylint: disable=protected-access
            design.panel,
            origin,
            design.features,
            stats=previous.frozen_scale,
        )
        return dataclasses.replace(previous, _state=current)

    def inputs(self, origin: int, *, arrays: bool = False) -> tuple[
        polars_state.State,
        abc.Iterator[tuple[int, pl.DataFrame | _pooled.Batch]],
    ]:
        """Prepare prediction state and released training rows as of origin.

        With arrays, rows that need no table arrive ready for an estimator.
        """
        design, transformed = self, None
        if self.plan.targets.active:
            history = polars_retained.history(self.plan, self.panel, origin)
            transformed = self.plan.transform(history, origin)
            panel = dataclasses.replace(self.panel, frame=transformed[0])
            design = dataclasses.replace(self, panel=panel)
        features = self.features
        if features is None:
            features = _features(self.plan, design.panel, origin)
        # Rolling sums must start where they will after saving and opening.
        # Those of complete rows read only the values of their own window.
        complete = isinstance(features, _polars_complete.Complete)
        issued = features if complete or self.plan.width is None else None
        state = polars_state.state(
            self.plan, self.panel, origin, issued, transformed
        )
        return state, _polars_batches.batches(
            design, origin, features, arrays=arrays
        )

    @property
    def feature_names(self) -> tuple[str, ...]:
        """Return ordered estimator input columns."""
        names = (*self.names, *self.plan.fields.known, *self.plan.dates.names)
        if self.plan.strategy == "stacked":
            names += ("horizon",)
        return names

    def fit(
        self,
        origin: int,
        *,
        retain: bool = False,
        keep_last_n: int | None = None,
        partial: bool = False,
    ) -> PolarsFitted:
        """Fit only on issued features and labels released before origin.

        With partial, series that start too late for this origin stay out.
        """
        design = self.resolve(origin)
        if partial:
            design = design.started(origin)
        return design.train(
            # In-sample estimates read the tables again.
            *design.inputs(origin, arrays=not retain),
            retain=retain,
            keep_last_n=keep_last_n,
        )

    def train(
        self,
        state: polars_state.State,
        batches: abc.Iterable[tuple[int, pl.DataFrame | _pooled.Batch]],
        *,
        retain: bool,
        keep_last_n: int | None = None,
    ) -> PolarsFitted:
        """Fit the requested models on prepared batches."""
        engine = _library("polars")
        if not isinstance(retain, bool):
            raise ValueError("Expected fitted to be a boolean")
        keep_last_n = polars_retained.validate(self.plan, keep_last_n)
        diagnostics = []
        origin, names = state.origin, self.feature_names
        fitted = {name: {} for name in self.models}
        for lead, train in polars_diagnostics.watch(batches, state, self.panel):
            batch = train
            if not isinstance(train, _pooled.Batch):
                batch = _polars_batches.from_table(
                    train, names, self.sample_weight
                )
            batch = dataclasses.replace(
                batch, same_units=self.plan.lags.same_units
            )
            # Free the table, because an estimator can copy the arrays.
            train = train if retain else None
            *_, last = self.models
            for name, estimator in self.models.items():
                fitted[name][lead] = learner = batch.fit(
                    estimator,
                    # Nothing reads the arrays after the last estimator.
                    preserve=retain or name != last,
                    fit_kwargs=self.fit_kwargs.get(name),
                )
                if retain:
                    diagnostics.append(
                        polars_diagnostics.collect(
                            train,
                            lead,
                            name,
                            _forest_steps.predict(learner, batch.design.copy()),
                            stacked=self.plan.strategy == "stacked",
                        )
                    )
            # The next lead needs the memory of these arrays.
            batch = None
        values = None
        if retain:
            values = polars_diagnostics.restore(
                diagnostics,
                polars_retained.history(self.plan, self.panel, origin),
                self.plan,
                state.inverse,
            )
        return PolarsFitted(
            fitted,
            names,
            self.plan,
            state,
            self.panel.dates.cast(engine.Int64)[origin],
            _fitted=values,
            _keep_last_n=keep_last_n,
        )


def _features(
    plan: polars_state.Plan, panel: polars_input.Panel, origin: int
) -> polars_alignment.FeatureTable | _polars_complete.Complete:
    """Build features for a single origin on the retained target history."""
    history = polars_retained.history(plan, panel, origin)
    if history is panel.frame:
        complete = _polars_complete.build(plan, history, origin)
        if complete is not None:
            return complete
    return plan.features(history, origin)


def _shared(
    plan: polars_state.Plan, panel: polars_input.Panel
) -> polars_alignment.FeatureTable | None:
    """Build features for all origins unless they depend on the origin."""
    limit = plan.max_history
    if plan.targets.active or (limit is not None and limit < panel.count):
        return None
    history = polars_retained.history(plan, panel, panel.count)
    return plan.features(history, panel.count)


def prepare(
    data: polars_input.Source,
    models: polars_options.Models | None,
    horizon: int | abc.Sequence[int],
    freq: str | int,
    known: abc.Sequence[str],
    past: abc.Sequence[str],
    static: abc.Sequence[str],
    strategy: str,
    lags: abc.Sequence[int],
    lag_transforms: lt.Requests | None,
    group_lag_transforms: polars_group.Requests | None,
    groupby: abc.Sequence[str],
    time_agg: str | None,
    expanding: bool,
    ewm: float | None,
    rolling: abc.Sequence[int],
    seasonal: abc.Sequence[tuple[int, int]],
    statistics: abc.Sequence[str] | None,
    quantiles: abc.Sequence[float] | None,
    offset: int,
    max_history: int | None,
    differences: int | abc.Sequence[int] | str,
    log1p: bool,
    scale: str | bool,
    *,
    boxcox: bool = False,
    season_length: int | None = None,
    global_transformer: Any = None,
    target_transforms: abc.Sequence[Any] | None = None,
    freeze_scale: bool = False,
    date_features: abc.Sequence[str] = (),
    date_encoding: str = "raw",
    date_timezone: str = "UTC",
    known_by_horizon: _horizon_features.Selection | None = None,
    sample_weight: str | None = None,
    validation_gap: int | None = None,
    fit_kwargs: polars_options.FitOptions | None = None,
    reuse: bool = True,
) -> Design:
    """Share publication-checked features unless their start date rolls.

    Set reuse to False for a single origin. The features are then computed
    with the training rows and freed with them.
    """
    if max_history is not None:
        max_history = _validation.positive(max_history, "max_history")
    leads = _leads(horizon)
    if validation_gap:
        if isinstance(leads, range):
            leads = range(1 + validation_gap, leads.stop + validation_gap)
        else:
            leads = tuple(lead + validation_gap for lead in leads)
    if not isinstance(freq, str):
        freq = _validation.positive(freq, "freq")
    lineup = polars_options.resolve_models(models)
    options = polars_options.fit_options(lineup, fit_kwargs)
    choices = ("direct", "recursive", "stacked")
    if not isinstance(strategy, str) or strategy not in choices:
        raise ValueError("strategy must be direct, stacked or recursive")
    spec = columnar_spec.validate(
        lags,
        rolling,
        seasonal,
        expanding,
        ewm,
        statistics,
        quantiles,
        offset,
        has_transforms=lag_transforms is not None
        or group_lag_transforms is not None,
    )
    lag_spec = polars_group.build(
        spec, lag_transforms, group_lag_transforms, groupby, time_agg
    )
    names = lag_spec.names
    dates = polars_dates.validate(
        freq, date_features, date_encoding, date_timezone
    )
    fields = polars_input.columns(
        known, past, static, names + dates.names, lag_spec.groups, sample_weight
    )
    automatic = polars_options.automatic(differences, season_length)
    if automatic and target_transforms is not None:
        raise ValueError("Cannot combine auto and target_transforms")
    if automatic and global_transformer is not None:
        raise ValueError("Use an invertible global_transformer alone")
    targets = polars_targets.validate(
        () if automatic else differences,
        log1p,
        scale,
        boxcox=boxcox,
        global_transformer=global_transformer,
        target_transforms=target_transforms,
        freeze_scale=freeze_scale,
    )
    plan = polars_state.Plan(
        fields,
        lag_spec,
        strategy,
        leads,
        freq,
        max_history,
        targets,
        freeze_scale,
        dates=dates,
    )
    plan = plan.with_selection(known_by_horizon)
    panel = polars_input.align(
        polars_input.read(
            data,
            fields,
            freq,
            sample_weight=sample_weight,
            allow_missing=bool(plan.known_by_horizon),
        ),
        freq,
        # Historical validation only needs the final label cutoff.
        1 if validation_gap is not None else plan.horizon,
    )
    features = None
    if reuse and automatic is None:
        features = _shared(plan, panel)
    return Design(
        panel,
        features,
        names + fields.extra,
        plan,
        lineup,
        sample_weight,
        options,
        automatic,
        dates.table(panel.dates),
    )
