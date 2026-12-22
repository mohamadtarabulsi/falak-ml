# SPDX-License-Identifier: SUL-1.0
"""Restarts a distributed search from completed origin forecasts."""

from collections import abc
import dataclasses
import hashlib
import importlib
from importlib import metadata
import json
import os
from pathlib import Path
import tempfile
from typing import Any

import numpy as np
import pandas as pd

from falak_ml.forecast import _distributed_xgboost as xgb
from falak_ml.forecast import _output
from falak_ml.forecast import panel
from falak_ml.forecast.data import DataSource, read_data
from falak_ml.forecast.distributed import (
    fit_distributed,
    FittedDistributed,
    load_distributed,
)
from falak_ml.forecast.pooled import (
    _dependencies,
    _parameters,
    _Pooled,
    _workers,
)
from falak_ml.forecast.tuning import _Grid, tune, TuningResult

# Subclasses can change training behavior without changing get_params().
# pylint: disable=unidiomatic-typecheck
_PACKAGES = (
    "falak-ml",
    "numpy",
    "pandas",
    "scikit-learn",
    "lightgbm",
    "dask",
    "distributed",
)
_FORMAT = "distributed-tuning-1"
_DIGEST = hashlib.sha256().digest_size


def _settings(value: Any) -> Any:
    """Preserves distinct settings and rejects code or unstable repr values."""
    if type(value) in {str, bool, int, float, type(None)}:
        return value
    if type(value) in {list, tuple}:
        return (type(value).__name__, [_settings(v) for v in value])
    if type(value) is dict and all(isinstance(k, str) for k in value):
        return {k: _settings(v) for k, v in value.items()}
    raise ValueError("Use plain numeric, string or list estimator settings")


def _encode(data: Any) -> bytes:
    """Encodes a reproducible metadata record."""
    return json.dumps(
        data, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode("ascii")


def _configuration(model: _Pooled, versions: dict) -> bytes:
    """Fingerprints training settings independently of scheduler addresses."""
    if type(model) is not _Pooled:
        raise TypeError("Use distributed_model for every candidate")
    distributed, _, lightgbm = _dependencies()
    _workers(model.client, distributed)
    template = model.estimator
    if (
        template is not None
        and type(template) is not lightgbm.DaskLGBMRegressor
        and not xgb.matches(template)
    ):
        raise TypeError("Use a DaskLGBMRegressor or DaskXGBRegressor template")
    params = _parameters(template, lightgbm)
    if isinstance(params, xgb.Parameters):
        versions = dict(
            versions, xgboost=importlib.import_module("xgboost").__version__
        )
        params = dict(params)
    params.pop("client", None)  # The explicit client always takes precedence.
    return _encode(
        (
            _FORMAT
            + ("-direct" if model.strategy == "direct" else "")
            + ("-mixed" if model.mix_rows else "")
            + ("-scaled" if model.scale else "")
            + ("-log1p" if model.log1p else "")
            + (f"-diff{model.differences}" if model.differences else ""),
            versions,
            sorted(model.client.nthreads().values()),
            model.partitions,
            model.calendar,
            dataclasses.asdict(model.spec),
            _settings(params),
        )
    )


def _key(
    configuration: bytes,
    history: pd.DataFrame,
    future: pd.DataFrame | None,
    freq: str,
    *,
    horizon: int | None = None,
) -> bytes:
    """Hashes only the exact inputs visible to this candidate at this origin."""
    digest = hashlib.sha256()

    def append(value: bytes) -> None:
        digest.update(len(value).to_bytes(8, "little"))
        digest.update(value)

    append(configuration)
    if future is None:
        append(_encode(("final-fit", freq, horizon)))
    else:
        append(_encode((freq, future.attrs["forecast_origin"].isoformat())))
    for attr in ("forecast_releases", "forecast_known_at"):
        releases = pd.DatetimeIndex(history.attrs.get(attr, ())).to_numpy()
        append(_encode(releases.dtype.str))
        append(releases.tobytes())
    for frame in (history,) if future is None else (history, future):
        append(_encode((len(frame), list(frame.columns))))
        for name, column in frame.items():
            if name == "unique_id":
                append(_encode(column.tolist()))
            else:
                # Panel windows contain strictly typed dates and numbers.
                array = column.to_numpy()
                append(_encode(array.dtype.str))
                append(array.tobytes())
    return digest.digest()


def _read(path: Path, key: bytes, count: int) -> np.ndarray | None:
    """Bounds reads by the forecast grid and rejects stale or torn writes."""
    size = _DIGEST + 8 * count
    try:
        with path.open("rb") as source:
            record = source.read(size + 1)
    except FileNotFoundError:
        return None
    if len(record) != size:
        return None
    payload = record[_DIGEST:]
    if record[:_DIGEST] != hashlib.sha256(key + payload).digest():
        return None
    values = np.frombuffer(payload, dtype="<f8")
    return values if np.isfinite(values).all() else None


def _write(path: Path, key: bytes, values: np.ndarray) -> None:
    """Publishes a complete forecast or leaves the previous entry untouched."""
    payload = values.astype("<f8", copy=False).tobytes()
    with tempfile.NamedTemporaryFile(
        dir=path.parent, delete=False
    ) as temporary:
        staging = Path(temporary.name)
        try:
            temporary.write(hashlib.sha256(key + payload).digest())
            temporary.write(payload)
            temporary.flush()
            os.fsync(temporary.fileno())
            temporary.close()
            os.replace(staging, path)
        finally:
            staging.unlink(missing_ok=True)


@dataclasses.dataclass(frozen=True)
class _Candidate:
    """Wraps one forecaster without access to scores or unreleased outcomes."""

    model: _Pooled
    configuration: bytes
    directory: Path

    def __call__(
        self, history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> pd.DataFrame:
        grid = future[["unique_id", "ds"]].copy()
        key = _key(self.configuration, history, future, freq)
        path = self.directory / f"{key.hex()}.fvpred"
        values = _read(path, key, len(grid))
        if values is None:
            forecasts = self.model(history, future, freq=freq)
            values = _output.aligned(grid, forecasts)
            _write(path, key, values)
        return grid.assign(prediction=values)

    def fit(
        self, data: pd.DataFrame, horizon: int, options: dict
    ) -> tuple[FittedDistributed, Path]:
        """Recovers the winning model or publishes a new deployment fit."""
        series = panel.prepare(
            data, freq=options.get("freq", "D"), known=options.get("known", ())
        )
        rows = series.frame
        if (rows["available_at"] >= series.next_date).any():
            raise ValueError(
                "fit_best requires available_at strictly before the next "
                "forecast origin. Trim the unpublished suffix of y."
            )
        if (limit := options.get("max_history")) is not None:
            rows = rows.groupby("unique_id", sort=False).tail(int(limit))
        key = _key(self.configuration, rows, None, series.freq, horizon=horizon)
        model = self.model
        for path in sorted(self.directory.glob(f"{key.hex()}-*.fvmodel")):
            try:
                recovered = load_distributed(
                    path, client=model.client, partitions=model.partitions
                )
                if path.name == _filename(path, key):
                    return recovered, path
            except (FileNotFoundError, ValueError):
                continue

        fitted = fit_distributed(
            rows, model, freq=series.freq, known=series.known, horizon=horizon
        )
        with tempfile.TemporaryDirectory(dir=self.directory) as temporary:
            staging = Path(temporary) / "model"
            fitted.save(staging, data_only=True)
            path = self.directory / _filename(staging, key)
            os.replace(staging, path)
        return fitted, path


def _filename(path: Path, key: bytes) -> str:
    """Binds even a valid archive to the exact inputs used to train it."""
    with path.open("rb") as source:
        digest = hashlib.file_digest(source, lambda: hashlib.sha256(key))
    return f"{key.hex()}-{digest.hexdigest()}.fvmodel"


@dataclasses.dataclass(frozen=True, eq=False)
class DistributedTuningResult(TuningResult):
    """A comparison with optional deployment weights and their archive path."""

    fitted: FittedDistributed | None = None
    model_path: Path | None = None


def tune_distributed(
    data: DataSource,
    models: abc.Mapping[str, _Pooled],
    *,
    checkpoint_dir: str | Path,
    horizon: int,
    windows: int,
    holdout: int,
    fit_best: bool = False,
    **kwargs: Any,
) -> DistributedTuningResult:
    """Tunes distributed candidates and checkpoints each complete forecast.

    Args:
        data: Aligned panel accepted by tune.
        models: Named distributed_model configurations, optionally from grid.
        checkpoint_dir: Private client-side directory retained across retries.
        horizon: Number of periods per forecast.
        windows: Number of validation origins.
        holdout: Number of later origins reserved for the selected model.
        fit_best: Fit and save the winner after scoring, using the latest
            labeled history and respecting max_history. All labels must be
            published strictly before the next forecast origin.
        **kwargs: Other tune options except time_limit and suggestion searches.

    Returns:
        A tuning result with the original winning configuration in best.
        With fit_best, fitted is ready for prediction and model_path is a
        portable archive for load_distributed. Otherwise both are None.
        A retry can use fresh Dask clients. The same visible histories,
        forecast grids, settings and software versions reuse predictions.
        Actuals and scores are always recomputed from the supplied panel.
    """
    if kwargs.get("time_limit") is not None:
        raise ValueError("time_limit depends on cache hits and cannot resume")
    if not isinstance(fit_best, bool):
        raise ValueError("fit_best must be a boolean")
    lineup = _output.lineup(models)
    directory = Path(checkpoint_dir)
    _dependencies()
    versions = {name: metadata.version(name) for name in _PACKAGES}
    cached = {
        name: _Candidate(model, _configuration(model, versions), directory)
        for name, model in lineup.items()
    }
    directory.mkdir(parents=True, exist_ok=True)
    if fit_best:
        # Take one snapshot of external files and lazy data sources.
        data = read_data(data)
    result = tune(
        data,
        cached,
        horizon=horizon,
        windows=windows,
        holdout=holdout,
        **kwargs,
    )
    parameters = models.settings() if isinstance(models, _Grid) else {}
    names = set(result.validation["model"])
    result = dataclasses.replace(
        result,
        best={result.best_model: lineup[result.best_model]},
        parameters={k: v for k, v in parameters.items() if k in names},
    )
    fitted, path = (
        cached[result.best_model].fit(data, int(horizon), kwargs)
        if fit_best
        else (None, None)
    )
    return DistributedTuningResult(
        **vars(result), fitted=fitted, model_path=path
    )
