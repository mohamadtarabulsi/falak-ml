# SPDX-License-Identifier: SUL-1.0
"""Fits one distributed tree regressor across an aligned panel."""

from collections import abc
import dataclasses
import importlib
from typing import Any
import warnings

import numpy as np
import pandas as pd

from falak_ml.forecast._types import ForecasterBase
from falak_ml.forecast import _booster_tables
from falak_ml.forecast import _distributed_mix
from falak_ml.forecast import _distributed_ranks
from falak_ml.forecast import _distributed_xgboost as xgb
from falak_ml.forecast import _pooled
from falak_ml.forecast import _regression_features as features
from falak_ml.forecast import _tree_tables
from falak_ml.forecast import _validation
from falak_ml.forecast import pooled_features
from falak_ml.forecast import transforms
from falak_ml.forecast.regression import _training, regression


@dataclasses.dataclass(frozen=True)
class _Block:
    """Holds one worker's training rows and state for recursive prediction."""

    rows: features.Array
    last: features.Array
    tail: features.Array
    known: features.Array


def _prepare(
    values: features.Array,
    known: features.Array,
    spec: features.Features,
    keep: np.ndarray | None = None,
) -> _Block:
    """Computes lag features for complete series, then stacks training rows."""
    count = values.shape[1]
    origins = spec.history(values)
    # At each origin only the next date's known features accompany its label.
    rows = np.concatenate(
        (
            origins[:, :-1],
            known[:, spec.width : count],
            values[:, spec.width :, None],
        ),
        axis=2,
    )
    if keep is not None:
        rows = rows[keep]
    return _Block(
        rows.reshape(-1, rows.shape[-1]),
        origins[:, -1].copy(),
        values[:, -spec.width :].copy(),
        known[:, count:].copy(),
    )


def _predict(
    block: _Block, model: Any, spec: features.Features, baseline: float
) -> features.Array:
    """Advances each series with its forecasts, including any reporting gap."""
    size, horizon = block.known.shape[:2]
    path = np.empty((size, spec.width + horizon))
    path[:, : spec.width] = block.tail
    origin = block.last
    for step in range(horizon):
        if step:
            origin = spec.advance(path[:, step : step + spec.width], origin)
        inputs = np.column_stack((origin, block.known[:, step]))
        if isinstance(model, _tree_tables.Forest):
            estimates = model.predict(inputs)
        else:
            estimates = model.predict(inputs, num_threads=1) + baseline
        if estimates.shape != (size,) or not np.isfinite(estimates).all():
            raise ValueError("Expected one finite prediction per ID.")
        path[:, spec.width + step] = estimates
    return path[:, spec.width :]


def _center(params: dict, targets: features.Array) -> float | None:
    """Uses the pooled mean for squared error even on uneven workers."""
    if (
        params.get("objective")
        in (
            None,
            "regression",
            "regression_l2",
            "l2",
            "mean_squared_error",
            "mse",
            "l2_root",
            "root_mean_squared_error",
            "rmse",
        )
        and params.get("boost_from_average", True)
        and not params.get("reg_sqrt", False)
    ):
        # Distributed LightGBM can weight worker means equally even when the
        # workers hold different numbers of rows. Center exactly once here.
        params["boost_from_average"] = False
        return float(targets.mean())
    return None


def _dependencies() -> tuple[Any, Any, Any]:
    """Loads the distributed backend only for users who request it."""
    try:
        return (
            importlib.import_module("distributed"),
            importlib.import_module("dask.array"),
            importlib.import_module("lightgbm.dask"),
        )
    except ImportError as error:
        raise ImportError(
            "Install falak-ml[pooled] for distributed training."
        ) from error


def _workers(client: Any, distributed: Any) -> int:
    """Checks the scheduler and worker transport before sending any rows."""
    if (
        not isinstance(client, distributed.Client)
        or client.status != "running"
        or client.asynchronous
    ):
        raise ValueError("Expected a running synchronous Dask Client.")
    workers = client.nthreads()
    if not workers or any(key.startswith("inproc:") for key in workers):
        raise ValueError(
            "Training needs active networked workers. Use processes=True."
        )
    return len(workers)


def _parameters(estimator: Any, lightgbm: Any) -> dict:
    """Validates an optional template and returns fresh parameters."""
    params = {"random_state": 0, "verbosity": -1}
    if estimator is not None:
        if xgb.matches(estimator):
            return xgb.parameters(estimator)
        if not isinstance(estimator, lightgbm.DaskLGBMRegressor):
            raise TypeError(
                "Expected a DaskLGBMRegressor or Dask XGBoost regressor."
            )
        params = estimator.get_params()
    return params


def _model(params: dict, client: Any, lightgbm: Any) -> Any:
    """Binds fresh estimator parameters to a synchronous client."""
    if isinstance(params, xgb.Parameters):
        return xgb.build(params, client)
    return lightgbm.DaskLGBMRegressor(**dict(params, client=client))


def _fit(
    model: Any,
    arrays: Any,
    parts: list,
    baseline: float | None,
    *,
    weighted: bool = False,
) -> Any:
    """Trains a booster or returns None if the global mean suffices."""
    data = arrays.concatenate(parts, axis=0)
    # The sklearn constructor always supplies n_jobs=None. Dask
    # derives thread counts from its workers and warns even for None.
    with warnings.catch_warnings():
        if model.get_params().get("n_jobs") is None:
            warnings.filterwarnings(
                "ignore",
                r"^Parameter n_jobs will be ignored\.$",
                UserWarning,
                r"^lightgbm\.(basic|dask)$",
            )
        options = {"sample_weight": data[:, 0]} if weighted else {}
        labels = data[:, -1] - (baseline or 0.0)
        model = _distributed_ranks.train(
            model, parts, data[:, int(weighted) : -1], labels, **options
        )
    if xgb.matches(model):
        return _booster_tables.convert(model, "xgboost")
    local = model.to_local().booster_
    # Even with boost_from_average disabled, an unsplit tree can
    # restore a worker-weighted intercept. For squared error the
    # optimal constant is the mean of the individual training rows.
    if (
        baseline is not None
        and local.num_trees() == 1
        and local.dump_model()["tree_info"][0]["num_leaves"] == 1
    ):
        return None
    return local


@dataclasses.dataclass(frozen=True)
class _Pooled(ForecasterBase):
    """Partitions series for feature calculation, pooled fit and prediction."""

    client: Any
    estimator: Any
    partitions: int | None
    spec: features.Features | pooled_features.Features
    calendar: bool
    mix_rows: bool = False
    scale: bool = False
    log1p: bool = False
    differences: tuple[int, ...] = ()
    strategy: str = "recursive"

    def __call__(
        self, history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> pd.DataFrame:
        """Fits a fresh model at each origin using only released targets."""
        if self.strategy == "direct" or isinstance(
            self.spec, pooled_features.Features
        ):
            distributed_cv = importlib.import_module(
                f"{__package__}.distributed_cv"
            )
            return distributed_cv.direct(self, history, future, freq)
        if self.differences or self.log1p:
            base = dataclasses.replace(self, differences=(), log1p=False)
            return transforms.transform(
                base, differences=self.differences, log1p=self.log1p
            )(history, future, freq=freq)
        distributed, arrays, lightgbm = _dependencies()
        workers = _workers(self.client, distributed)
        panel = features.make_panel(history, future, freq, self.calendar)
        size, count = panel.targets.shape
        if count <= self.spec.width:
            raise ValueError(
                f"Need at least {self.spec.width + 1} observations per ID."
            )
        if self.scale:
            targets, center, divisor = _pooled.standardize(panel.targets)
            panel = dataclasses.replace(panel, targets=targets)
        params = _parameters(self.estimator, lightgbm)
        # Reconstruct historical releases without building lag matrices on
        # the client. Eligibility uses only the number of potential origins.
        empty = np.empty((size, count - self.spec.width + 1, 0))
        training = _training(
            history, future, panel.targets, empty, panel.known[:, :count]
        )
        total, keep = training.eligible(1)
        if not total:
            raise ValueError("No training examples with published features")
        labels = panel.targets[:, self.spec.width :]
        baseline = _center(params, labels if keep is None else labels[keep])
        model = _model(params, self.client, lightgbm)
        sections = np.array_split(
            np.arange(size), min(size, self.partitions or workers)
        )
        # LightGBM uses Dask's active client for some synchronization calls.
        with self.client.as_current():
            predictions = self._fit_predict(
                panel, sections, model, arrays, baseline, keep
            )
        if self.scale:
            with np.errstate(over="ignore", invalid="ignore"):
                predictions = predictions * divisor + center
            if not np.isfinite(predictions).all():
                raise ValueError("Rescaled predictions must be finite.")
        panel.keys["prediction"] = predictions.ravel()
        return panel.keys.sort_index()

    def _fit_predict(
        self,
        panel: features.Panel,
        sections: list,
        model: Any,
        arrays: Any,
        baseline: float | None,
        keep: np.ndarray | None,
    ) -> features.Array:
        """Keeps the expanded lag matrix on workers throughout training."""
        spec = self.spec
        n_rows = panel.targets.shape[1] - spec.width
        n_columns = (
            len(spec.lags)
            + 2 * len(spec.windows)
            + len(spec.ewm)
            + panel.known.shape[2]
            + 1
        )
        blocks = []
        shapes = []
        jobs = []
        try:
            for group in sections:
                mask = None if keep is None else keep[group]
                count = len(group) * n_rows if mask is None else int(mask.sum())
                block = self.client.submit(
                    _prepare,
                    panel.targets[group],
                    panel.known[group],
                    spec,
                    mask,
                    pure=False,
                )
                blocks.append(block)
                shapes.append((count, n_columns))
            parts = _distributed_mix.parts(
                self.client, arrays, blocks, shapes, self.mix_rows
            )
            local = _fit(model, arrays, parts, baseline)
            if local is None:
                horizon = panel.known.shape[1] - panel.targets.shape[1]
                return np.full((len(panel.targets), horizon), baseline)
            for block in blocks:
                jobs.append(
                    self.client.submit(
                        _predict,
                        block,
                        local,
                        spec,
                        baseline or 0.0,
                        pure=False,
                    )
                )
            return np.concatenate(self.client.gather(jobs), axis=0)
        finally:
            for task in (*jobs, *blocks):
                task.release()


def distributed_model(
    client: Any,
    *,
    estimator: Any = None,
    partitions: int | None = None,
    mix_rows: bool = False,
    scale: bool = False,
    log1p: bool = False,
    differences: int | abc.Sequence[int] = (),
    strategy: str = "recursive",
    lags: abc.Sequence[int] = (1, 2, 7),
    windows: abc.Sequence[int] = (7,),
    ewm: abc.Sequence[float] = (0.3,),
    calendar: bool = True,
) -> _Pooled:
    """Builds a pooled regressor trained across Dask worker processes.

    Args:
        client: Caller-managed synchronous Dask Client.
        estimator: DaskLGBMRegressor (default), DaskXGBRegressor or
            DaskXGBRFRegressor template. Each fit uses a fresh regressor.
            XGBoost uses bounded CPU histogram trees for squared error.
        partitions: Number of whole-series blocks. Defaults to the worker
            count and cannot exceed the number of IDs.
        mix_rows: Shuffle eligible rows to balance ranges across workers.
        scale: Standardize each series using its released training history
            before computing lags and fitting. Forecasts retain original units.
        log1p: Apply log(1+y) before differencing. Requires y above -1.
        differences: Positive lag or ordered lags to difference before scaling.
            Predictions are restored to levels without log bias correction.
        strategy: Recursive rollout or one direct booster per fitted lead.
        lags: One-based offsets from the first unknown target.
        windows: Lengths for trailing means and population deviations.
        ewm: Exponential smoothing weights, seeded with the first observation.
        calendar: Include cyclical time features and a weekend flag.

    Returns:
        A callable for run, backtest or predict. All IDs must share a calendar.
        The input panel and returned forecasts fit in client memory. Workers
        build lag features and fit a shared model for each training lead.
    """
    if strategy not in ("recursive", "direct"):
        raise ValueError("Expected recursive or direct strategy")
    if not isinstance(mix_rows, bool):
        raise ValueError("Expected a boolean mix_rows")
    if partitions is not None:
        partitions = _validation.positive(partitions, "partitions")
    spec = regression(
        lags=lags, windows=windows, ewm=ewm, calendar=calendar, scale=scale
    ).spec
    recipe = transforms.transform(
        regression, log1p=log1p, differences=differences
    )
    if recipe.lags is None:
        raise ValueError("Expected fixed differencing lags")
    return _Pooled(
        client,
        estimator,
        partitions,
        spec,
        calendar,
        mix_rows,
        scale,
        log1p,
        recipe.lags,
        strategy,
    )
