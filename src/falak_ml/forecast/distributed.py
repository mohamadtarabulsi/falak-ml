# SPDX-License-Identifier: SUL-1.0
"""Fits, checkpoints and resumes one global, distributed regression model."""

from collections import abc
import dataclasses
from typing import Any

import pandas as pd

from falak_ml.forecast import _distributed_history as history
from falak_ml.forecast import _distributed_partitions as partitions_api
from falak_ml.forecast import _distributed_transforms as targets
from falak_ml.forecast import _prediction_hooks as hooks
from falak_ml.forecast import _ragged, _remote, _types, _validation
from falak_ml.forecast.data import DataSource
from falak_ml.forecast.persistence import load_regression, save_regression
from falak_ml.forecast.pooled import _dependencies, _Pooled, _workers

# Distributed and local prediction share the same fitted regression state.
# pylint: disable=protected-access


def _validate(model: Any) -> None:
    """Rejects configurations outside the distributed model family."""
    if not isinstance(model, _Pooled):
        raise TypeError("Expected a distributed_model configuration")


@dataclasses.dataclass
class FittedDistributed:
    """A checkpointable additive model with optional Dask prediction."""

    _local: targets.Local
    _client: Any
    _partitions: int | None

    @property
    def origin(self) -> pd.Timestamp:
        """Returns the next forecast date."""
        return self._local.origin

    @property
    def training_rows(self) -> tuple[int, ...]:
        """Counts eligible positive-weight rows in the most recent fit."""
        return self._local.training_rows

    @property
    def n_trees(self) -> int:
        """Returns the total tree count including all checkpoint rounds."""
        return sum(
            len(tree.roots) for tree in targets.inner(self._local)._estimators
        )

    def make_future_dataframe(self, horizon: int | None = None) -> pd.DataFrame:
        """Returns the expected keys for future features."""
        return self._local.make_future_dataframe(horizon)

    def get_missing_future(
        self, future: DataSource, horizon: int | None = None
    ) -> pd.DataFrame:
        """Lists missing keys in a partial future table, including offline."""
        return self._local.get_missing_future(future, horizon)

    def make_future_dask(self, horizon: int | None = None) -> Any:
        """Builds a Dask DataFrame of expected future keys on workers."""
        return self.get_missing_future_dask(None, horizon)

    def get_missing_future_dask(
        self, future: Any, horizon: int | None = None
    ) -> Any:
        """Returns missing keys on workers for a partial Dask DataFrame.

        Pass None for the full grid. Compute the result to surface duplicate
        or unexpected keys. Prediction also checks values and release times.
        """
        return partitions_api.predict(
            self._local,
            self._client,
            self._partitions,
            horizon,
            future,
            keys=True,
        )

    def predict_dask(
        self,
        horizon: int | None = None,
        *,
        future: Any = None,
        before_predict: hooks.Before | None = None,
        after_predict: hooks.After | None = None,
    ) -> Any:
        """Returns a Dask DataFrame of worker predictions in sorted ID order.

        Args:
            horizon: Positive forecast length, defaulting to the fit horizon.
            future: Dask DataFrame of the required future rows, including
                known_at for known features. Workers validate all rows.
            before_predict: Worker callback on each partition's feature frame.
            after_predict: Worker callback on each partition's predictions in
                target units. Both hooks follow predict's validation rules.
                Hooks must be serializable and safe to retry.

        Returns:
            Distributed forecast partitions. Compute or write with the same
            client to materialize results and surface worker validation errors.
        """
        return partitions_api.predict(
            self._local,
            self._client,
            self._partitions,
            horizon,
            future,
            keys=False,
            before_predict=before_predict,
            after_predict=after_predict,
        )

    def predict(
        self,
        horizon: int | None = None,
        *,
        future: DataSource | None = None,
        before_predict: hooks.Before | None = None,
        after_predict: hooks.After | None = None,
    ) -> pd.DataFrame:
        """Forecasts by partition or locally if offline or using callbacks.

        Args:
            horizon: Positive number of periods, defaulting to the fit horizon.
            future: Target-date covariates and release times, when configured.
            before_predict: Returns a finite DataFrame matching the features'
                index and columns. Each hook sees all IDs locally once per step.
            after_predict: Returns a finite Series of forecasts in original
                units with unchanged index. Recursion uses these values.

        Returns:
            One forecast per series and period, ordered by ID and target date.
        """
        inputs = self.make_future_dataframe(horizon)
        schema = targets.inner(self._local)._schema
        if future is not None:
            inputs = schema.future(future, inputs, self.origin)
        elif schema.known:
            raise ValueError("Expected future rows with known features")
        return self._predict_frame(
            inputs, horizon, before_predict, after_predict
        )

    def _predict_frame(
        self,
        inputs: pd.DataFrame,
        horizon: int | None,
        before_predict: hooks.Before | None,
        after_predict: hooks.After | None,
    ) -> pd.DataFrame:
        """Uses the release checks of the calling schema or validation panel."""
        leads, dates = targets.grid(self._local, horizon)
        if (
            self._client is None
            or before_predict is not None
            or after_predict is not None
        ):
            rows = self._local._predict_frame(
                inputs, leads, dates, before_predict, after_predict
            )
            return targets.restrict(self._local, rows)
        return partitions_api.predict_batches(
            self._local, self._client, self._partitions, inputs, leads, dates
        )

    def update(self, new_data: DataSource) -> "FittedDistributed":
        """Advances lag state in place for all IDs without changing trees."""
        self._local.update(new_data)
        return self

    def subset(self, ids: abc.Sequence[str | int]) -> "FittedDistributed":
        """Returns an independent forecast state for selected fitted IDs."""
        return dataclasses.replace(self, _local=self._local.subset(ids))

    def update_dask(
        self, new_data: Any, *, as_of: str | pd.Timestamp | None = None
    ) -> "FittedDistributed":
        """Advances lags in place from contiguous Dask rows without refitting.

        Supply every fitted ID starting at origin. All observations must be
        released before the new common origin, which must equal as_of if set.
        If any partition fails validation, the checkpoint stays unchanged.
        """
        self._local = history.advance(
            self._local,
            self._client,
            self._partitions,
            new_data,
            as_of,
            transfer=False,
        )
        return self

    def transfer_dask(
        self, data: Any, *, as_of: str | pd.Timestamp | None = None
    ) -> "FittedDistributed":
        """Forecasts new IDs using existing trees and fresh lag state.

        Supply complete histories in a Dask DataFrame using the fitted schema.
        The new origin cannot precede the checkpoint and must equal as_of if
        set. Returns a separate forecaster and leaves the source unchanged.
        """
        local = history.advance(
            self._local,
            self._client,
            self._partitions,
            data,
            as_of,
            transfer=True,
        )
        return dataclasses.replace(self, _local=local)

    def refresh_dask(
        self,
        new_data: Any,
        model: _Pooled,
        *,
        sample_weight: str | None = None,
        as_of: str | pd.Timestamp | None = None,
    ) -> "FittedDistributed":
        """Returns an extended ensemble fitted to worker-resident arrivals.

        Supply contiguous Dask rows starting at origin for every fitted ID.
        Use a matching distributed_model with a running client. Pass a
        weight column or an expected new origin as for fit_distributed_frame.
        The source checkpoint can be offline.
        """
        return self._extend(new_data, model, sample_weight, as_of, refresh=True)

    def resume_dask(
        self,
        data: Any,
        model: _Pooled,
        *,
        sample_weight: str | None = None,
        as_of: str | pd.Timestamp | None = None,
    ) -> "FittedDistributed":
        """Adds trees on full Dask histories, including the saved boundary.

        Checks the last observed targets and releases at the saved origin.
        Older target revisions cannot be detected from a compact checkpoint.
        """
        return self._extend(data, model, sample_weight, as_of, refresh=False)

    def _extend(self, data, model, sample_weight, as_of, *, refresh):
        _validate(model)
        local = history.fit_workers(
            data,
            model,
            targets.inner(self._local)._schema,
            targets.saved_horizon(self._local),
            self._local,
            refresh=refresh,
            sample_weight=sample_weight,
            as_of=as_of,
        )
        return FittedDistributed(local, model.client, model.partitions)

    def save(self, path: _types.Path, *, data_only: bool = False) -> None:
        """Writes the numerical checkpoint without a client or raw history."""
        save_regression(self._local, path, data_only=data_only)

    def to_local(self) -> targets.Local:
        """Creates an independent local forecaster with the same trees."""
        return self._local.subset(targets.inner(self._local)._ids)

    def resume(
        self,
        data: DataSource,
        model: _Pooled,
        *,
        sample_weight: str | None = None,
    ) -> "FittedDistributed":
        """Adds new trees fitted to the previous model's per-lead residuals.

        Args:
            data: Full history through the same or a later date. Each ID
                must have enough rows for the original feature definition.
            model: A distributed_model with the same features and an active
                client. Its estimator configures only the additional trees.
            sample_weight: Optional nonnegative weight column for this fit.

        Returns:
            A fresh forecaster retaining all previous trees. Each new
            XGBoost block starts with a base score of zero.
        """
        _validate(model)
        local = history.fit(
            data,
            model,
            targets.inner(self._local)._schema,
            targets.saved_horizon(self._local),
            self._local,
            sample_weight=sample_weight,
        )
        return FittedDistributed(local, model.client, model.partitions)

    def refresh(
        self,
        new_data: DataSource,
        model: _Pooled,
        *,
        sample_weight: str | None = None,
    ) -> "FittedDistributed":
        """Fits extra trees on per-lead residuals from new observations only.

        Args:
            new_data: Contiguous rows for all fitted IDs from this origin
                through a common end date. Supply the original known inputs
                and release times. All data must be available strictly before
                the new forecast origin.
            model: A distributed_model with the original feature settings and
                an active client. Its estimator configures the extra trees.
            sample_weight: Optional nonnegative weight column for this fit.

        Returns:
            A new model with the additional trees and updated lags. Training
            excludes origins without released lags or target-date inputs.
            Each lead trains from origins within the batch only.

        Raises:
            ValueError: For gaps, revisions, incompatible features, unreleased
                data or a lead with no eligible training examples.
        """
        _validate(model)
        local = history.fit(
            new_data,
            model,
            targets.inner(self._local)._schema,
            targets.saved_horizon(self._local),
            self._local,
            refresh=True,
            sample_weight=sample_weight,
        )
        return FittedDistributed(local, model.client, model.partitions)


def fit_distributed(
    data: DataSource,
    model: _Pooled,
    *,
    freq: str = "D",
    known: abc.Sequence[str] = (),
    static: abc.Sequence[str] = (),
    horizon: int | abc.Sequence[int] = 1,
    sample_weight: str | None = None,
) -> FittedDistributed:
    """Fits a reusable global squared-error model on Dask workers.

    Args:
        data: Observed targets on regular series with a common end date.
        model: A distributed_model configuration with a synchronous client.
        freq: Pandas calendar frequency.
        known: Numerical target-date covariates released at known_at.
        static: Numeric attributes fixed and known before each series begins.
        horizon: Forecast length or increasing direct leads.
        sample_weight: Optional nonnegative weight column for training.

    Returns:
        A distributed forecaster with portable local prediction state.
    """
    _validate(model)
    schema = _ragged.Schema(
        freq, _ragged.names(known), _ragged.names(static), (), ()
    )
    fit = history.fit(data, model, schema, horizon, sample_weight=sample_weight)
    return FittedDistributed(fit, model.client, model.partitions)


@_remote.reads
def load_distributed(
    path: _types.Path,
    *,
    client: Any = None,
    partitions: int | None = None,
    trusted: bool = False,
    sha256: str | None = None,
) -> FittedDistributed:
    """Restores the origin and trees from a FittedDistributed.save file.

    Args:
        path: Checkpoint to read.
        client: Optional running client. Omit it for local inference.
        partitions: Optional maximum count of prediction tasks.
        trusted: Open a file with Python objects, which can run code.
    """
    if partitions is not None:
        partitions = _validation.positive(partitions, "partitions")
    if client is not None:
        _workers(client, _dependencies()[0])
    fitted = load_regression(path, trusted=trusted)
    targets.validate_checkpoint(fitted)
    return FittedDistributed(fitted, client, partitions)
