# SPDX-License-Identifier: SUL-1.0
"""Exercises local tracking, native loading and trusted pyfunc prediction."""

import importlib
from pathlib import Path
import types
from unittest import mock
import warnings

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import mlflow as tracking

# MLflow 3.19 writes its files with a function that Python 3.14 deprecates.
pytestmark = pytest.mark.filterwarnings(
    r"ignore:codecs\.open\(\) is deprecated:DeprecationWarning"
)


def _fit():
    """Fits multiple leads on shops that have different amounts of history."""
    parts = []
    for name, length in [("A", 46), ("B", 38)]:
        parts.append(
            pd.DataFrame(
                {
                    "unique_id": name,
                    "ds": pd.date_range(end="2025-02-28", periods=length),
                    "y": np.arange(length, dtype=float) ** 2,
                    "promo": np.arange(length) % 3,
                    "known_at": pd.Timestamp("2024-11-01"),
                }
            )
        )
    return forecast.fit_regression(
        pd.concat(parts, ignore_index=True),
        forecast.regression(strategy="stacked"),
        horizon=[1, 3],
        known=["promo"],
    )


@pytest.fixture(name="client")
def _tracking_client(tmp_path, monkeypatch):
    """Stores experiment logs and model files in a fresh local directory."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_DISABLE_TELEMETRY", "true")
    monkeypatch.setenv("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")
    pytest.importorskip("alembic")
    with warnings.catch_warnings():
        # MLflow constructs one of its own response schemas with Any.
        warnings.filterwarnings(
            "ignore",
            message=".*Any type hint is inferred as AnyType.*",
            category=UserWarning,
            module=r"mlflow\.types\.type_hints",
        )
        api = pytest.importorskip("mlflow")
        importlib.import_module("mlflow.pyfunc")
    previous = api.get_tracking_uri()
    try:
        database = tmp_path / "db.sqlite"
        api.set_tracking_uri(f"sqlite:///{database}")
        yield api
    finally:
        api.set_tracking_uri(previous)


def test_active_run_records_metrics_and_preserves_forecast_checks(client):
    fitted = _fit()
    future = fitted.make_future_dataframe().assign(
        promo=[3, 1, 2, 4], known_at="2025-02-28"
    )
    expected = fitted.predict(future=future)
    with client.start_run() as run:
        info = tracking.log_mlflow(
            fitted, name="sales", metrics={"validation_mae": 0.25}
        )
        assert client.active_run().info.run_id == info.run_id == run.info.run_id
    assert client.get_run(info.run_id).data.metrics == {"validation_mae": 0.25}
    logged = client.get_logged_model(info.model_id)
    assert logged.name == "sales"
    assert logged.params["origin"] == fitted.origin.isoformat()
    flavor = info.flavors["python_function"]
    assert flavor["loader_module"] == tracking.__name__
    assert flavor["data"] == "data/model.falak"
    assert not flavor.get("code")
    model = client.pyfunc.load_model(info.model_uri)
    native = tracking.load_mlflow(info.model_uri)
    pd.testing.assert_frame_equal(native.predict(future=future), expected)
    pd.testing.assert_frame_equal(model.predict(future.iloc[::-1]), expected)
    pd.testing.assert_frame_equal(model.predict(future), expected)
    with pytest.raises(ValueError, match="without y"):
        model.predict(future.assign(y=1))
    with pytest.raises(ValueError, match="exactly one row"):
        model.predict(future.iloc[:-1])
    with pytest.raises(ValueError, match="strictly before"):
        model.predict(future.assign(known_at=fitted.origin))
    with pytest.raises(TypeError, match="DataFrame"):
        model.predict("path.csv")


def test_opens_and_closes_own_run(client):
    data = pd.DataFrame(
        {"ds": pd.date_range("2025-01-01", periods=45), "y": np.arange(45)}
    )
    fitted = forecast.fit_regression(data, horizon=3)
    assert client.active_run() is None
    info = tracking.log_mlflow(fitted)
    assert client.active_run() is None
    assert client.get_run(info.run_id).info.status == "FINISHED"
    restored = tracking.load_mlflow(info.model_uri)
    pd.testing.assert_frame_equal(restored.predict(), fitted.predict())


@pytest.mark.parametrize("bad", [None, "", "models:/../a", "file:///model"])
def test_only_logged_uris(bad):
    with pytest.raises(ValueError, match="log_mlflow"):
        tracking.load_mlflow(bad)


def test_missing_extra():
    with mock.patch.object(importlib, "import_module", side_effect=ImportError):
        with pytest.raises(ImportError, match="falak-ml"):
            tracking.load_mlflow("models:/m-a1")


def test_invalid_parameters_before_tracking():
    fitted = _fit()
    with pytest.raises(TypeError, match="fitted regression"):
        tracking.log_mlflow(None)
    with pytest.raises(ValueError, match="model name"):
        tracking.log_mlflow(fitted, name=" ")
    with pytest.raises(TypeError, match="metrics"):
        tracking.log_mlflow(fitted, metrics="mae")
    with pytest.raises(ValueError, match="metric name"):
        tracking.log_mlflow(fitted, metrics={"": 1})
    for bad in [None, True, "bad", np.nan, np.inf]:
        with pytest.raises(ValueError, match="numeric metrics"):
            tracking.log_mlflow(fitted, metrics={"mae": bad})


def test_native_loader_limits_download_and_rejects_symlinks(tmp_path):
    api = mock.Mock()
    api.get_logged_model.return_value = types.SimpleNamespace(
        artifact_location="file:///tracking/model/"
    )
    other = tmp_path / "model.falak"
    other.write_bytes(b"outside download directory")

    def redirect(*, artifact_uri, dst_path):
        assert artifact_uri == "file:///tracking/model/data/model.falak"
        path = Path(dst_path) / "model.falak"
        path.symlink_to(other)
        return str(path)

    api.artifacts.download_artifacts.side_effect = redirect
    with mock.patch.object(importlib, "import_module", return_value=api):
        with pytest.raises(ValueError, match="downloaded Falak archive"):
            tracking.load_mlflow("models:/m-1")
    api.pyfunc.load_model.assert_not_called()
