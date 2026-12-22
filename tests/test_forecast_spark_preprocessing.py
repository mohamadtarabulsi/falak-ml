# SPDX-License-Identifier: SUL-1.0
"""Exercises persisted training designs on two Spark workers."""

import pandas as pd
import pytest

from falak_ml.forecast import spark_pooled
from tests import test_forecast_ridge_preprocessing as reference
from tests import test_forecast_spark_pooled as pooled

pytestmark = pytest.mark.spark
_session = pooled._session  # pylint: disable=protected-access


@pytest.mark.parametrize("strategy, features", reference.DESIGNS)
def test_reuse(session, strategy, features, tmp_path):
    """Checks native Spark inspection and fitted model lifecycle."""
    parts, local, options = reference.inputs(strategy, features)
    data = session.createDataFrame(pd.concat(parts)).repartition(2)
    with spark_pooled.preprocess_spark_ridge(data, **options) as cache:
        rows = cache.to_frame().toPandas()
        reference.compare(cache, rows, local, parts, tmp_path)
    with pytest.raises(ValueError, match="closed"):
        cache.to_frame()


def test_no_positive_weight(session):
    """Rejects an unusable training pool when materializing the cache."""
    parts, _, options = reference.inputs("direct")
    data = session.createDataFrame(pd.concat(parts).assign(weight=0.0))
    with pytest.raises(ValueError, match="No positive sample_weight"):
        spark_pooled.preprocess_spark_ridge(data, **options)


def test_worker_lags(session, tmp_path):
    """Fresh and frozen lag models run entirely on Spark partitions."""

    def data(parts):
        return session.createDataFrame(pd.concat(parts, ignore_index=True))

    def fit(parts, **kwargs):
        return spark_pooled.fit_spark_ridge(data(parts), **kwargs)

    def predict(parts, **kwargs):
        return spark_pooled.predict_spark_ridge(
            data(parts), **kwargs
        ).toPandas()

    reference.check_workers(fit, predict, tmp_path)
