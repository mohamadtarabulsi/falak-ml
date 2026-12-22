# SPDX-License-Identifier: SUL-1.0
"""Builds regression training data from a release-checked rolling window."""

import dataclasses

import pandas as pd

from falak_ml.forecast import _global_design as design
from falak_ml.forecast import _horizon_features as horizon_features
from falak_ml.forecast import _input_scales as input_scales
from falak_ml.forecast import _ragged
from falak_ml.forecast import _transformed_regression as transformed
from falak_ml.forecast.fitted import PreparedRegression
from falak_ml.forecast.regression import _cutoffs, _Regression
from falak_ml.forecast.transforms import _Transform


@dataclasses.dataclass(eq=False)
class Roles:
    """Attaches released values and fixes static features across folds."""

    static: tuple[str, ...]
    past: tuple[str, ...]
    categorical: tuple[str, ...]
    _vocabulary: _ragged.Vocabulary | None = None
    _fixed: pd.DataFrame | None = None

    def attach(
        self,
        history: pd.DataFrame,
        source: pd.DataFrame,
        freq: str,
        known: tuple[str, ...],
        plan: horizon_features.Plan,
    ) -> _ragged.Schema:
        """Validates only the columns and dates released for this origin."""
        fixed = self.static + self.categorical
        observed = fixed + self.past
        if not observed:
            return _ragged.Schema(freq, known, (), (), (), plan)
        if any(key in known for key in observed):
            raise ValueError("Expected distinct covariate names")
        keys = pd.MultiIndex.from_frame(history[["unique_id", "ds"]])
        fields = [key for key in source if key in observed]
        raw = history[["unique_id", "ds", "y"]].reset_index(drop=True)
        raw[fields] = source.reindex(index=keys, columns=fields).reset_index(
            drop=True
        )
        if self._vocabulary is None:
            self._vocabulary = _ragged.vocabulary(raw, self.categorical)
        schema = _ragged.Schema(
            freq, (), self.static, self.past, self._vocabulary
        )
        values = schema.history(raw)
        if fixed:
            current = values.groupby("unique_id", sort=False)[
                list(fixed)
            ].first()
            if self._fixed is None:
                self._fixed = current
            elif not self._fixed.equals(current):
                raise ValueError("Static features cannot change between folds")
        history[list(observed)] = values[list(observed)].to_numpy()
        return dataclasses.replace(schema, known=known, known_by_horizon=plan)


def prepare(
    model: _Regression,
    recipe: _Transform | None,
    history: pd.DataFrame,
    future: pd.DataFrame,
    schema: _ragged.Schema,
    leads: range,
    sample_weight: str | None,
) -> PreparedRegression:
    """Applies the fold's transforms and reconstructs its publication delay."""
    if schema.past and model.strategy == "recursive" and leads[-1] > 1:
        raise ValueError("Use direct or stacked for multistep past features")
    if schema.known:
        history["known_at"] = pd.DatetimeIndex(
            history.attrs["forecast_known_at"]
        )
    if "forecast_releases" in history.attrs:
        history["available_at"] = pd.DatetimeIndex(
            history.attrs["forecast_releases"]
        )
    applied = None
    if recipe is not None:
        history, applied = transformed.prepare(history, recipe, leads)
    history, schema = input_scales.prepare(model, history, schema)
    # Automatic differences may trim a different prefix from each series.
    edges = design.boundaries(history)
    groups = []
    for group in design.blocks(
        history, schema, model, sample_weight=sample_weight, edges=edges
    ):
        training = dataclasses.replace(
            group.training, cutoffs=_cutoffs(group.training.dates, future)
        )
        groups.append(dataclasses.replace(group, training=training))
    return PreparedRegression(
        model,
        schema,
        tuple(history["unique_id"].to_numpy()[edges[:-1]]),
        leads,
        groups,
        future["ds"].iloc[0],
        history["y"].to_numpy()[edges[1:] - 1],
        applied,
    )
