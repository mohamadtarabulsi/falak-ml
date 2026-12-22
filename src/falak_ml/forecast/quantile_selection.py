# SPDX-License-Identifier: SUL-1.0
"""Choose a pooled forecaster by its rolling, calibrated quantile losses."""

from collections import abc
import copy
import dataclasses
import os
from pathlib import Path

import pandas as pd

from falak_ml.forecast import _horizon_features as horizon_features
from falak_ml.forecast import _origins
from falak_ml.forecast import _output
from falak_ml.forecast import _predictor_calibration
from falak_ml.forecast import _predictor_fit as fitting
from falak_ml.forecast import objects
from falak_ml.forecast import _quantile_selection as selection
from falak_ml.forecast import _quantile_selection_io as archive
from falak_ml.forecast import _validation
from falak_ml.forecast._predictor_fit import _backtests
from falak_ml.forecast._predictor_plan import selection_history
from falak_ml.forecast.data import DataSource
from falak_ml.forecast.predictor import Predictor
from falak_ml.forecast.regression import _Regression


@dataclasses.dataclass(frozen=True)
class QuantileSelection:
    """A refitted winner and the evidence for choosing it.

    Attributes:
        predictor: A fitted Predictor containing the winner and its
            single-member ensemble. Call predict_quantiles for deployment.
        selected_model: The winning recipe name.
        leaderboard: Lead-weighted validation scores, best first.
        validation: Historical quantile forecasts on scored windows only,
            including each forecast's point estimate and calibration count.
    """

    predictor: Predictor
    selected_model: str
    leaderboard: pd.DataFrame
    validation: pd.DataFrame

    _policy: selection.Policy = dataclasses.field(repr=False)

    _rows: pd.DataFrame = dataclasses.field(repr=False)
    _windows: int = dataclasses.field(repr=False)

    @objects.writes
    def save(
        self, path: str | os.PathLike[str], *, data_only: bool = False
    ) -> None:
        """Stores the selection, including training data and forecast errors.

        The winner must support Predictor.save. The file is replaced only
        after the scores, forecasts and calibration policy have been checked.
        """
        with objects.fallback(self, path, data_only):
            archive.save(self, Path(path))

    @classmethod
    @objects.reads
    def load(
        cls,
        path: str | os.PathLike[str],
        *,
        trusted: bool = False,
        sha256: str | None = None,
    ) -> "QuantileSelection":
        """Restores a selection and replays its scoring without retraining."""
        if objects.stored(path):
            return objects.restored(path, cls, trusted)
        return cls(*archive.load(Path(path)))

    def predict_quantiles(
        self, future: DataSource | None = None
    ) -> pd.DataFrame:
        """Forecasts with the original quantiles and calibration groups.

        Pass future covariates in the format accepted by Predictor.predict.
        Each forecast reports its effective calibration_scope and sample size.
        """
        targets = self.predictor.predict(future)
        fit = self.predictor._state  # pylint: disable=protected-access
        return self._policy.forecast(fit, targets)


def _deploy(config, history, trial, winner, windows, calibration_windows):
    """Freezes the choice before fitting any subsequent calibration fold."""
    recipes = {winner: trial.recipes[winner]}
    rows = trial.validation
    origins = sorted(rows["origin"].unique())[-windows:]
    validation = rows[rows["model"].eq(winner) & rows["origin"].isin(origins)]
    held = _backtests(config, history, calibration_windows, None, recipes)
    fit = fitting.Fit(
        history,
        recipes,
        config.refit(history, recipes),
        selection.with_ensemble(validation),
        {winner: 1},
        None,
        selection.with_ensemble(held),
    )
    _predictor_calibration.check(fit, config.horizon)
    return fit


def select_quantiles(
    data: DataSource,
    models: abc.Mapping[str, _Regression] | None = None,
    *,
    horizon: int,
    quantiles: abc.Sequence[float] = (0.1, 0.5, 0.9),
    warmup_windows: int = 9,
    windows: int | None = None,
    cutoffs: _origins.Cutoffs | None = None,
    calibration: selection.Groups = "pooled",
    fallback: str = "pooled",
    average: str = "micro",
    calibration_windows: int = 9,
    step: int | None = None,
    horizon_weight: abc.Sequence[float] | None = None,
    freq: str = "D",
    known: abc.Sequence[str] = (),
    past: abc.Sequence[str] = (),
    static: abc.Sequence[str] = (),
    categorical: abc.Sequence[str] = (),
    sample_weight: str | None = None,
    known_by_horizon: horizon_features.Selection | None = None,
) -> QuantileSelection:
    """Selects a recipe by quantile loss, breaking ties in input order.

    Each scored forecast uses only errors from earlier origins with outcomes
    published strictly before its issue time. Signed errors pool within each
    model, lead and calibration group. The winner gets fresh calibration windows
    after selection and a final refit on the complete history.

    Args:
        data: History in Predictor format with optional release timestamps.
        models: Named regression or lag_regression recipes. Defaults to the
            same linear and tree candidates as Predictor.
        horizon: Number of future periods per series.
        quantiles: Distinct probabilities in (0, 1), with equal importance.
        warmup_windows: Initial forecast windows used only to collect errors.
        windows: Later forecast origins used in the leaderboard (default 3).
        cutoffs: Explicit issue dates or unique_id and origin pairs instead
            of windows and step. The first warmup_windows distinct dates
            collect errors and all remaining dates contribute to selection.
        calibration: Pool errors by lead ("pooled"), separately for each
            series ("series"), or by a mapping from every ID to its group.
        fallback: For sparse groups, use all IDs for that model and lead
            ("pooled") or fail ("error"). Applies to all quantiles together.
        average: "micro" ranks by pooled pinball. "macro" ranks by mean
            per-series weighted quantile loss and requires nonzero absolute
            target volume on the scored leads of every evaluated series.
        calibration_windows: Disjoint horizon blocks withheld for deployment.
        step: Distance between selection origins, defaulting to horizon.
        horizon_weight: Nonnegative score weights by lead, starting at one.
        freq: Shared pandas frequency.
        known: Future inputs supplied with known_at timestamps.
        past: Observed features released with the target.
        static: Numeric features constant within each series.
        categorical: Categorical features constant within each series.
        sample_weight: Optional column of model training weights.
        known_by_horizon: Subsets of known inputs by forecast lead.

    Returns:
        The deployable winner, its name, scores and validation forecasts.

    Raises:
        ValueError: If the data or parameters are invalid, or there are
            too few released errors for a requested quantile.
        TypeError: If a candidate is not a pooled regression recipe.
    """
    warmup_windows = _validation.positive(warmup_windows, "warmup_windows")
    count = _origins.windows(windows, step, cutoffs)
    calibration_windows = _validation.positive(
        calibration_windows, "calibration_windows"
    )
    levels = _validation.levels(quantiles)
    if levels is None:
        raise ValueError("Expected quantiles")
    predictor = Predictor(
        horizon,
        freq=freq,
        known=known,
        past=past,
        static=static,
        categorical=categorical,
        sample_weight=sample_weight,
        known_by_horizon=known_by_horizon,
        metric="mae",
        horizon_weight=horizon_weight,
    )
    config = predictor._config  # pylint: disable=protected-access
    recipes = _output.lineup(
        config.defaults() if models is None else copy.deepcopy(models)
    )
    if not all(isinstance(model, _Regression) for model in recipes.values()):
        raise TypeError("Expected regression or lag_regression candidates")
    history = config.normalize(data)
    prefix = selection_history(history, calibration_windows * config.horizon)
    policy = selection.policy(
        history["unique_id"].unique(),
        calibration,
        levels,
        fallback,
        average,
        calibration_windows,
    )

    # A trial contains only out-of-fold forecasts. No candidate has been
    # refitted on the complete panel or seen a deployment window yet.
    planned = warmup_windows + count if cutoffs is None else None
    rows = _backtests(config, prefix, planned, step, recipes, cutoffs=cutoffs)
    windows = rows["origin"].nunique() - warmup_windows
    if windows <= 0:
        raise ValueError("Expected scored cutoffs after warmup_windows")
    trial = fitting.Fit(prefix, recipes, {}, rows, {}, None)
    validation = selection.rolling(trial, windows, policy)
    leaderboard = selection.rank_models(
        validation, config.objective.horizon_weight, average
    )
    winner = leaderboard.at[0, "model"]
    predictor._fit = _deploy(  # pylint: disable=protected-access
        config, history, trial, winner, windows, calibration_windows
    )
    return QuantileSelection(
        predictor, winner, leaderboard, validation, policy, rows, windows
    )
