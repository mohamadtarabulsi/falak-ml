# SPDX-License-Identifier: SUL-1.0
"""Measures changes in held-out loss under one-covariate perturbations."""

# The predictor owns the fitted contexts and their feature schemas.
# pylint: disable=protected-access

from collections import abc
import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _budget
from falak_ml.forecast import _input_scales as input_scales
from falak_ml.forecast import _predictor_fit as fitting
from falak_ml.forecast import _ragged
from falak_ml.forecast._importance_sampling import Options
from falak_ml.forecast._predictor_local import LocalMember
from falak_ml.forecast._predictor_local import needs_panel
from falak_ml.forecast.fitted import FittedRegression


def _inputs(
    config: fitting.Config, features: abc.Sequence[str] | None
) -> tuple[str, ...]:
    """Checks requests against the original unencoded covariate names."""
    names = config.known + config.past + config.static + config.categorical
    requested = names if features is None else _ragged.names(features)
    if not requested:
        raise ValueError("Expected at least one declared covariate to test")
    if any(
        not isinstance(name, str) or name not in names for name in requested
    ):
        raise ValueError("Expected declared covariate names")
    if len(set(requested)) != len(requested):
        raise ValueError("Expected distinct covariate names")
    return requested


def _tabular_draw(
    member: FittedRegression, name: str, values: np.ndarray
) -> FittedRegression:
    """Applies a draw in the regressor's cached input representation."""
    schema = member._schema
    numeric = schema.past + schema.static
    extra = member._context.extra.copy()
    if name in numeric:
        extra[:, numeric.index(name)] = values
        if name in input_scales.selected(schema):
            copies = schema.scales.copy(name, member._ids, values)
            extra[:, numeric.index(input_scales.column(name))] = copies
    else:
        offset = len(numeric)
        for column, levels in schema.vocabulary:
            if name == column:
                extra[:, offset : offset + len(levels)] = values[
                    :, None
                ] == np.asarray(levels)
                break
            offset += len(levels)
    context = dataclasses.replace(member._context, extra=extra)
    return dataclasses.replace(member, _context=context)


@dataclasses.dataclass(frozen=True)
class _Feature:
    """Represents one input per active target date or per series."""

    name: str
    values: np.ndarray
    replacement: float | int | str
    targets: np.ndarray | None = None
    past: bool = False

    def _history(
        self, history: pd.DataFrame, values: np.ndarray
    ) -> pd.DataFrame:
        """Changes the latest past reading or every copy of a static value."""
        result = history.copy()
        if self.past:
            last = ~history["unique_id"].duplicated(keep="last")
            result.loc[last, self.name] = values
        else:
            codes, _ = pd.factorize(history["unique_id"], sort=True)
            result[self.name] = values[codes]
        return result

    def perturb(
        self,
        fit: fitting.Fit,
        future: pd.DataFrame | None,
        rng: np.random.Generator | None,
    ) -> tuple[fitting.Fit, pd.DataFrame | None]:
        """Changes the same raw values for all fitted models in one draw."""
        values = (
            np.repeat(self.replacement, len(self.values))
            if rng is None
            else rng.permutation(self.values)
        )
        if self.targets is not None:
            changed = future.copy()
            changed.loc[self.targets, self.name] = values
            return fit, changed
        members = {}
        history = None
        for key, member in fit.members.items():
            if isinstance(member, FittedRegression):
                members[key] = _tabular_draw(member, self.name, values)
            else:
                if history is None:
                    history = self._history(fit.history, values)
                members[key] = dataclasses.replace(member, history=history)
        return dataclasses.replace(fit, members=members), future


@dataclasses.dataclass(frozen=True)
class Experiment:
    """Evaluates original and perturbed forecasts at the same origin."""

    fit: fitting.Fit
    config: fitting.Config
    model: str

    def _feature(
        self,
        name: str,
        future: pd.DataFrame | None,
        fit: fitting.Fit,
        *,
        replace: bool,
        ids: np.ndarray,
    ) -> _Feature:
        """Selects eligible values in the prediction schema's column order."""
        config = self.config
        if name in config.known:
            plan = dict(config.known_by_horizon)
            active = [
                name in plan.get(lead, config.known)
                for lead in range(1, config.horizon + 1)
            ]
            targets = np.tile(active, len(future) // config.horizon)
            targets &= future["unique_id"].isin(ids).to_numpy()
            return _Feature(
                name,
                future.loc[targets, name].to_numpy(),
                self.fit.history[name].median() if replace else 0.0,
                targets=targets,
            )
        past = name in config.past
        values = fit.history.drop_duplicates("unique_id", keep="last")[name]
        replacement = 0.0
        if replace:
            # Use the full training reference even on a sampled holdout.
            full = self.fit.history
            if past:
                replacement = full[name].median()
            else:
                static = full.drop_duplicates("unique_id")[name].to_numpy()
                if name in config.categorical:
                    labels, counts = np.unique(static, return_counts=True)
                    replacement = labels[counts.argmax()]
                else:
                    replacement = np.median(static)
        return _Feature(name, values.to_numpy(), replacement, past=past)

    def _loss(
        self,
        fit: fitting.Fit,
        future: pd.DataFrame | None,
        actuals: pd.DataFrame,
    ) -> float:
        """Scores after forecasting, using the primary leaderboard criterion."""
        rows = fit.predict(future, self.model).merge(
            actuals, on=["unique_id", "ds"], validate="1:1"
        )
        objective = self.config.objective
        return float(objective.leaderboard(rows)[objective.keys[0]].iloc[0])

    def _reads(self, fit: fitting.Fit, name: str) -> bool:
        """Tells whether any of the forecasting models receives an input."""
        used = fit.counts if self.model == "ensemble" else (self.model,)
        # Local and pretrained models only receive the known inputs.
        return name in self.config.known or any(
            not isinstance(fit.members[key], LocalMember) for key in used
        )

    def _changed(self, feature, fit, future, actuals, rng, baseline) -> float:
        """Scores one draw, without a forecast if no model reads the input."""
        if not self._reads(fit, feature.name):
            return baseline
        return self._loss(*feature.perturb(fit, future, rng), actuals)

    def _holdout(
        self,
        future: pd.DataFrame | None,
        actuals: pd.DataFrame,
        options: Options,
    ) -> tuple[fitting.Fit, pd.DataFrame | None, pd.DataFrame]:
        """Checks every release before selecting series or shuffle donors."""
        if future is not None:
            member = self.fit.first
            schema = _ragged.Schema(
                self.config.freq,
                self.config.known,
                (),
                (),
                (),
                self.config.known_by_horizon,
            )
            future = schema.future(
                future,
                member.make_future_dataframe(),
                member.origin,
                range(1, self.config.horizon + 1),
            ).drop(columns="y")
        ids = options.sample(actuals["unique_id"].unique())
        if ids is None:
            return self.fit, future, actuals
        selected = actuals["unique_id"].isin(ids)
        actuals = actuals.loc[selected].reset_index(drop=True)
        if needs_panel(self.fit.members):
            # Only the selected peers change. Keep the rest of the system
            # intact for every prediction, including its baseline.
            return self.fit, future, actuals
        if future is not None:
            keep = future["unique_id"].isin(ids)
            future = future.loc[keep].reset_index(drop=True)
        return self.fit.subset(ids), future, actuals

    def measure(
        self,
        future: pd.DataFrame | None,
        actuals: pd.DataFrame,
        *,
        features: abc.Sequence[str] | None,
        options: Options,
    ) -> pd.DataFrame:
        """Scores complete rounds so every input has the same draw count."""
        requested = _inputs(self.config, features)
        # No ranking keys or patience. Only elapsed time can stop a run.
        budget = _budget.Budget(options.time_limit, None, [])
        fit, future, actuals = self._holdout(future, actuals, options)
        budget.start()
        baseline = self._loss(fit, future, actuals)
        if options.relative and baseline == 0:
            raise ValueError("relative importance requires a positive baseline")
        replace = options.method == "replacement"
        # Common shuffles make feature order and feature subsets immaterial.
        ids = actuals["unique_id"].unique()
        inputs = [
            self._feature(name, future, fit, replace=replace, ids=ids)
            for name in requested
        ]
        shuffles = [
            None if replace else np.random.default_rng(options.seed)
            for _ in inputs
        ]
        losses = {name: [] for name in requested}
        for _ in range(options.rounds):
            for feature, rng in zip(inputs, shuffles, strict=True):
                losses[feature.name].append(
                    self._changed(feature, fit, future, actuals, rng, baseline)
                )
            if budget.finished(actuals, options.rounds):
                break
        series = actuals["unique_id"].nunique()
        return pd.DataFrame(
            [
                {
                    "model": self.model,
                    "feature": feature.name,
                    "metric": self.config.objective.keys[0],
                    **options.summarize(baseline, losses[feature.name]),
                    "n_values": len(feature.values),
                    "n_rows": len(actuals),
                    "n_series": series,
                }
                for feature in inputs
            ]
        )
