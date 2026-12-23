# SPDX-License-Identifier: SUL-1.0
"""Compare, ensemble and update pooled forecasting models in one object."""

from collections import abc
import copy
import dataclasses
from typing import Any

from falak_ml import _other_names
from falak_ml.forecast import _backup_model, _budget, _ended, _lead_weights
from falak_ml.forecast import _missing_inputs, _origins, _row_loss
from falak_ml.forecast import _horizon_features as horizon_features
from falak_ml.forecast import _input_leaks, _integer_steps, _predictor_features
from falak_ml.forecast import _predictor_calibration as calibration
from falak_ml.forecast import _predictor_checks as checks
from falak_ml.forecast import _predictor_fit as fitting
from falak_ml.forecast import _predictor_presets as presets
from falak_ml.forecast import _predictor_minimum as minimum
from falak_ml.forecast import _predictor_plan as plan
from falak_ml.forecast import _predictor_io, _predictor_reports, _processors
from falak_ml.forecast import _predictor_quantiles, _types, _validation, objects
from falak_ml.forecast import _predictor_updates as updates
from falak_ml.forecast import _ragged, _series_split, _short_gaps, _short_series
from falak_ml.forecast import _predictor_validation as splits
from falak_ml.forecast.checkpoints import Checkpoint
from falak_ml.forecast.data import DataSource


@_other_names.explained(
    _other_names.FORECAST_ARGUMENTS, _other_names.FORECAST_METHODS
)
@_integer_steps.supported
class Predictor(
    _predictor_reports.Reports,
    updates.Updates,
    _predictor_quantiles.Quantiles,
    checks.Checks,
):
    """Train, compare, deploy and refresh a collection of pooled models.

    IDs may start on different dates but must end at a common cutoff,
    unless max_gap covers the difference or keep_ended is set.
    Validation respects release times at each historical origin.
    """

    def __init__(
        self,
        horizon: int,
        *,
        freq: _types.Freq = "D",
        known: abc.Sequence[str] = (),
        past: abc.Sequence[str] = (),
        static: abc.Sequence[str] = (),
        categorical: abc.Sequence[str] = (),
        sample_weight: str | None = None,
        known_by_horizon: horizon_features.Selection | None = None,
        metric: _row_loss.Metric = "balanced",
        direction: bool = False,
        direction_penalty: float | None = None,
        horizon_weight: abc.Sequence[float] | None = None,
        max_gap: int = 0,
        min_history: int = 0,
        keep_ended: bool = False,
        metric_period: int | None = None,
        missing_inputs: str | abc.Sequence[str] = "raise",
    ):
        """Declares the forecast grid, input roles and selection objective.

        Args:
            horizon: Number of future periods per ID.
            freq: Shared pandas frequency, or the distance between integer
                time steps. Use 1 for consecutive numbers in ds.
            known: Future numeric covariates with a known_at column.
            past: Observed numeric features available with the target.
            static: Numeric features constant within each ID.
            categorical: Categorical features constant within each ID.
            sample_weight: Optional column of nonnegative training weights.
            known_by_horizon: Known inputs by lead, for direct or stacked
                models. docs/horizon-features.md carries late values on.
            metric: "balanced", a Ranking, "mae", "rmse", "wape", "smape",
                "mape", "mase", "rmsse", "rmsle", "wcd" or a function from
                one model's forecast rows to a loss per row.
            direction: Rank by direction first with a point error metric.
            horizon_weight: Nonnegative importance by lead, starting at 1.
            direction_penalty: Cost per wrong direction in metric units.
            max_gap: Longest run of missing targets to replace with earlier
                values. Replacements are never scored. The default requires
                complete history.
            min_history: Rows a series needs to join training and validation.
                Shorter ones still get forecasts. See short_series.
            keep_ended: Train on series that stopped before the last date,
                such as delisted stocks, and score them in the windows they
                reached. They get no forecast. See ended_series.
            metric_period: Rows per season for mase and rmsse.
            missing_inputs: "fallback" also trains a model without the known
                inputs, for future rows where one is missing. Or list the
                inputs that can be missing. "raise" stops with an error.
        """
        horizon = _validation.positive(horizon, "horizon")
        known = _ragged.names(known)
        freq, start = _integer_steps.split(freq)
        self._config = fitting.Config(
            horizon,
            freq,
            known,
            _ragged.names(static),
            _ragged.names(categorical),
            _ragged.names(past),
            _row_loss.RowObjective(
                direction,
                metric,
                direction_penalty,
                _lead_weights.validate(horizon_weight, horizon),
                metric_period,
            ),
            sample_weight,
            horizon_features.normalize(
                known_by_horizon, known, range(1, horizon + 1), "stacked"
            ),
            _short_gaps.limit(max_gap),
            start,
            _short_series.minimum(min_history),
            _ended.enabled(keep_ended),
            _missing_inputs.choose(missing_inputs, known),
        )
        self._fit: fitting.Fit | None = None

    @classmethod
    def from_history(
        cls,
        data: DataSource,
        horizon: int,
        *,
        freq: _types.Freq | None = None,
        ignore: abc.Sequence[str] = (),
        **options: Any,
    ) -> "Predictor":
        """Builds an unfitted predictor with past inputs inferred once.

        Declare future and static inputs explicitly. Every other feature
        must be numeric and available with its row's target. Review
        input_schema before calling fit or fit_quantiles on training data.

        Args:
            data: Training history, excluding future and held-out rows.
            horizon: Number of future periods per ID.
            freq: Shared calendar or integer step. By default infer it.
            ignore: Columns to omit from discovery, such as internal IDs.
            **options: Predictor constructor options except past.

        Returns:
            A predictor with fixed input roles in source column order.
        """
        data, freq = _integer_steps.discover(data, freq)
        source, freq, past = _predictor_features.discover(
            data, freq, ignore, options
        )
        predictor = cls(horizon, freq=freq, past=past, **options)
        _integer_steps.check(predictor._config, source)
        return predictor

    def candidates(
        self,
        data: DataSource,
        *,
        preset: str | None = None,
        pretrained: bool = False,
        exclude: abc.Sequence[str] = (),
        tuning_data: DataSource | None = None,
        windows: splits.Windows | tuple[int, ...] = None,
        cutoffs: _origins.Cutoffs | None = None,
        step: int | None = None,
        calibration_windows: int = 0,
    ) -> dict[str, fitting.Recipe]:
        """Builds fresh recipes for the requested history without fitting.

        Arguments match fit. Pass both the same windows and calibration
        settings to preview the exact lineup. Edit the returned mapping
        and pass it as models to fit to customize a preset.
        """
        preset = presets.chosen(preset, pretrained)
        config, data = self._config.worded(data)
        data, tuning_data, _ = _series_split.split(config, data, tuning_data)
        history, windows, step, cutoffs, _ = splits.schedule(
            config,
            data,
            tuning_data,
            windows,
            step,
            cutoffs,
            calibration_windows,
            minimum.Requirements(None, preset, exclude, "raise", True),
        )
        _, candidates = plan.prepare(
            config,
            history,
            None,
            windows,
            step,
            cutoffs,
            preset,
            calibration_windows,
            exclude,
        )
        return candidates

    @_backup_model.paired
    def fit(
        self,
        data: DataSource,
        models: abc.Mapping[str, fitting.Recipe] | None = None,
        *,
        preset: str | None = None,
        pretrained: bool = False,
        exclude: abc.Sequence[str] = (),
        on_error: str = "raise",
        validation_refit: presets.Refit = "preset",
        tuning_data: DataSource | None = None,
        windows: splits.Windows | tuple[int, ...] = None,
        cutoffs: _origins.Cutoffs | None = None,
        step: int | None = None,
        calibration_windows: int = 0,
        ensemble_size: int = 10,
        prefer: str | None = None,
        weights: abc.Mapping[str, float] | None = None,
        time_limit: float | None = None,
        patience: int | None = None,
        keep: str = "all",
    ) -> "Predictor":
        """Compares candidates on rolling windows and refits on all history.

        Args:
            data: A frame or file containing ds, y, optional unique_id,
                declared inputs and their publication times.
            models: Named regression, neural or local recipes. A plain
                scikit-learn regressor becomes regression(regressor).
                Defaults to ridge, extremely randomized trees and naive.
            preset: Candidate set instead of models. Use fast, balanced,
                comprehensive, neural, medium_quality, high_quality,
                best_quality, pretrained_fast, pretrained,
                pretrained_ensemble or best. Short histories limit lags.
            pretrained: Let Chronos-3 small lead high_quality, which then
                equals pretrained_ensemble. It needs the chronos extra and
                downloads 311 MB once. Without it, high_quality learns from
                your data alone.
            exclude: Candidate names to omit before training.
            validation_refit: Refit pooled models every origin, once (False),
                every N origins, or "auto" for the rounded square root of
                the origin count. The default is "auto" for best_quality and
                best, True otherwise, apart from calibration and final fits.
            on_error: Use "skip" to discard candidates that fail, unless
                they have a weight and fail in calibration or the final
                refit. Data checks still raise. Defaults to "raise".
            tuning_data: Adjacent labeled suffix for rolling validation.
                Refit includes this suffix. Replaces windows and cutoffs.
            windows: Number of validation origins. Defaults to three, or
                fewer for a short series. A tuple fits successive blends then
                reserves its last count for evaluation. Requires all
                candidates and no search budget. "auto", the default for
                best_quality and best, picks up to five.
            cutoffs: First forecast dates for all IDs or a table of unique_id
                and origin pairs. Replaces windows and step. Each horizon must
                end before the reserved calibration period.
            step: Distance between adjacent origins, defaulting to horizon.
            calibration_windows: Horizon blocks reserved after selection to
                calibrate intervals and quantiles. Each refits all models.
            ensemble_size: Maximum greedy blend iterations, or one to deploy
                a single model.
            prefer: Candidate to keep unless the blend beats it with 90%
                confidence over at least three dates. Set by pretrained presets.
            weights: Your own blend, such as {"ridge": 0.7, "naive": 0.3}.
                Every candidate is still scored on past dates.
            time_limit: Seconds for the whole fit. The first model always
                finishes. A later one that runs out is in failed_models. With
                a limit, presets try quick models first.
            patience: Stop after this many trials without improvement.
            keep: "all" trains every candidate for use, and "blend" only
                those in the blend, which is faster. The leaderboard shows
                all of them either way.

        Returns:
            This predictor. A failed fit preserves any previous fit.
        """
        preset = presets.chosen(preset, pretrained)
        config, data = self._config.worded(data)
        budget = _budget.Budget(time_limit, patience, config.objective.keys)
        if isinstance(windows, tuple) and (
            budget.limited or on_error != "raise"
        ):
            raise ValueError(
                "Staged windows require on_error='raise' and no search budget"
            )
        data, tuning_data, apart = _series_split.split(
            config, data, tuning_data
        )
        history, windows, step, cutoffs, stages = splits.schedule(
            config,
            data,
            tuning_data,
            windows,
            step,
            cutoffs,
            calibration_windows,
            minimum.Requirements(models, preset, exclude, on_error),
        )
        rows = apart.join(history)
        _input_leaks.check(config, rows, models)
        config = config.scaled(rows)
        with _processors.every():
            state = fitting.compare(
                config,
                history,
                copy.deepcopy(models),
                windows,
                step,
                ensemble_size,
                budget,
                calibration_windows,
                cutoffs=cutoffs,
                preset=preset,
                exclude=exclude,
                on_error=on_error,
                stages=stages,
                prefer=prefer,
                weights=weights,
                ended=apart.ended,
                keep=keep,
                validation_refit=presets.cadence(
                    validation_refit, preset, windows, cutoffs
                ),
            )
        if calibration_windows:
            calibration.check(state, config.horizon)
        self._config = config
        self._fit = dataclasses.replace(state, short=apart.short)
        return self

    @_backup_model.paired
    def fit_single(
        self,
        data: DataSource,
        model: fitting.Recipe,
        *,
        name: str = "model",
        calibration_windows: int = 0,
    ) -> "Predictor":
        """Fits a chosen model without comparing candidates.

        Args:
            data: Training history in the same format as fit.
            model: A regression, neural or local forecast recipe.
            name: Model identifier for forecasts and the saved artifact.
            calibration_windows: Disjoint blocks to forecast before the
                final fit. Set a positive count to enable intervals.

        Returns:
            This predictor with an empty validation leaderboard.
        """
        config, data = self._config.worded(data)
        data, _, apart = _series_split.split(config, data)
        history = config.normalize(data)
        rows = apart.join(history)
        _input_leaks.check(config, rows, {name: model})
        config = config.scaled(rows)
        state = fitting.single(
            config,
            history,
            name,
            copy.deepcopy(model),
            calibration_windows,
            apart.ended,
        )
        if calibration_windows:
            calibration.check(state, config.horizon)
        self._config = config
        self._fit = dataclasses.replace(state, short=apart.short)
        return self

    @objects.writes
    def save(self, path: _types.Path, *, data_only: bool = False) -> None:
        """Stores history, validation rows, recipes and any fitted model.

        Args:
            path: Single file to create or replace.
            data_only: Raise an error if a model needs Python objects.
        """
        with objects.fallback(self, path, data_only):
            _predictor_io.save(path, self._config, self._state)

    @classmethod
    @objects.reads
    def load(
        cls,
        path: _types.Path,
        *,
        checkpoints: abc.Collection[Checkpoint] = (),
        trusted: bool = False,
        sha256: str | None = None,
    ) -> "Predictor":
        """Restores a saved predictor.

        Args:
            path: File written by Predictor.save.
            checkpoints: Recipes for local checkpoints used by its models.
            trusted: Open a file with Python objects, which can run code.
            sha256: From forecast.file_sha256. Refuses any other file.
        """
        if objects.stored(path):
            return objects.restored(path, cls, trusted)
        config, fit = _predictor_io.load(path, checkpoints=checkpoints)
        result = cls(config.horizon, **config.features())
        # pylint: disable-next=protected-access
        result._config, result._fit = config, fit
        return result
