# SPDX-License-Identifier: SUL-1.0
"""Fit a competing collection of predictive distributions from a Predictor."""

from collections import abc
from typing import Literal, TYPE_CHECKING

from falak_ml.forecast import _calendar_errors
from falak_ml.forecast import _input_leaks
from falak_ml.forecast import _predictor_fit as fitting
from falak_ml.forecast import _pretrained_presets as pretrained
from falak_ml.forecast import _quantile_series
from falak_ml.forecast import _row_loss
from falak_ml.forecast import _short_series
from falak_ml.forecast._types import Forecasters
from falak_ml.forecast.data import DataSource

if TYPE_CHECKING:
    from falak_ml.forecast.auto_quantiles import AutoQuantiles


class Quantiles:
    """Distribution selection using the predictor's calendar and features."""

    _config: fitting.Config

    def fit_quantiles(
        self,
        data: DataSource,
        models: Forecasters | None = None,
        *,
        windows: int | Literal["auto"] = "auto",
        preset: str | None = None,
        point_models: Forecasters | None = None,
        calibration_windows: int = 9,
        on_error: str = "raise",
        quantiles: abc.Sequence[float] = (0.1, 0.5, 0.9),
        step: int | None = None,
        max_history: int | None = None,
        average: str = "micro",
        ensemble: bool | str = True,
        by: abc.Sequence[str] = ("horizon",),
        min_samples: int = 8,
        prefer: str | None = None,
        rank_by: str = "quantile",
        time_limit: float | None = None,
        patience: int | None = None,
        on_candidate: abc.Callable | None = None,
    ) -> "AutoQuantiles":
        """Selects a distribution without changing any fitted point models.

        Row weights and lead-specific known inputs apply to direct and
        stacked quantile regressions, forests and calibrated regressions.
        Recursive variants of these models support weights only.
        Other engines follow the requested error policy.

        Args:
            data: Regular series ending together, with future known inputs
                as needed. Start dates may differ. Gaps, short series and
                series that ended follow the predictor's max_gap,
                min_history and keep_ended.
            models: Named native quantile or sample path recipes.
            windows: Number of validation origins shared by all candidates.
                "auto" uses up to five that leave enough earlier history.
            preset: Distribution lineup used when models is omitted, as in
                auto_quantiles.
            point_models: Point recipes to calibrate and compare on that grid.
            calibration_windows: Earlier origins for signed point errors.
            on_error: Use "skip" to record and exclude failed candidates.
            quantiles: Probabilities to return and score.
            step: Gap between validation origins. Defaults to the horizon.
            max_history: Optional trailing window of training rows.
            average: Quantile loss averaging, "micro" or "macro".
            ensemble: Whether to include a rolling quantile blend.
            by: Groups for blend fitting, such as horizon.
            min_samples: Minimum rows for a group-specific blend.
            prefer: Candidate to keep unless another beats it with 90%
                confidence over at least three dates. Pretrained presets set
                it.
            rank_by: Use "quantile" for distribution loss or "point" to
                apply the predictor's objective to held-out medians.
            time_limit: Soft seconds checked between trials, before ensembling.
            patience: Stop after this many completed trials without improvement.
            on_candidate: Called with (name, scores, progress) after each trial.
                Passes a score dict on success or None on failure.

        Returns:
            An independent AutoQuantiles result with a replayable leaderboard.
        """
        # Imports here avoid the circular dependency through archive support.
        # pylint: disable=import-outside-toplevel
        from falak_ml.forecast import _quantile_candidates as candidates
        from falak_ml.forecast.auto_quantiles import compete

        config = self._config
        if not isinstance(data, _quantile_series.Source):
            config, data = config.worded(data)
        _short_series.reject(self, "fit_quantiles", ("missing_inputs",))
        if rank_by not in ("quantile", "point"):
            raise ValueError("Expected rank_by='quantile' or 'point'")
        if rank_by == "point" and 0.5 not in quantiles:
            raise ValueError("Point ranking needs a median quantile (0.5)")
        rules = _quantile_series.rules(config)
        source = _quantile_series.read(data, rules)
        history, _ = config.checked(source.history)
        if history.groupby("unique_id")["ds"].max().nunique() > 1:
            raise _calendar_errors.uneven(history)
        _input_leaks.check(config, history)
        if config.sample_weight is not None or config.known_by_horizon:
            if pretrained.leads(preset):
                raise ValueError(
                    "Pretrained presets cannot use known_by_horizon or "
                    "sample_weight"
                )
            recipes = candidates.lineup(
                models,
                quantiles,
                preset,
                point_models=point_models,
                calibration_windows=calibration_windows,
                options=dict(
                    freq=config.freq,
                    known=config.known,
                    horizon=range(config.horizon),
                ),
                data=history,
            )
            models = {
                name: candidates.Training(
                    recipe, config.sample_weight, config.known_by_horizon
                )
                for name, recipe in recipes.items()
                # Only your own lineup may name a model without weights.
                if models is not None or name != "masked"
            }
            preset = point_models = None
        if config.objective.metric in _row_loss.SCALED:
            config = config.scaled(history)
        return compete(
            source,
            models,
            horizon=config.horizon,
            freq=config.freq,
            known=config.known,
            past=config.past,
            static=config.static,
            categorical=config.categorical,
            horizon_weight=config.objective.horizon_weight,
            windows=windows,
            preset=preset,
            point_models=point_models,
            calibration_windows=calibration_windows,
            on_error=on_error,
            quantiles=quantiles,
            step=step,
            max_history=max_history,
            average=average,
            ensemble=ensemble,
            by=by,
            min_samples=min_samples,
            prefer=prefer,
            objective=config.objective if rank_by == "point" else None,
            time_limit=time_limit,
            patience=patience,
            on_candidate=on_candidate,
            rules=rules,
        )
