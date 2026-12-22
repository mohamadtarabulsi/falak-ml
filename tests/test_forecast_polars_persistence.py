# SPDX-License-Identifier: SUL-1.0
"""Check portable Polars weights, restored state and archive validation."""

import json
import operator

import numpy as np
import pytest
from sklearn import ensemble, linear_model, neighbors, pipeline, preprocessing

from falak_ml.forecast import lag_transforms as lt
from falak_ml.forecast import polars_archive
from falak_ml.forecast.polars_fitted import PolarsFitted
from falak_ml.forecast.polars_persistence import load_polars, save_polars
from falak_ml.forecast.polars_run import fit_polars

pl = pytest.importorskip("polars")


def _panel(start=0, stop=36):
    return pl.DataFrame(
        [
            {
                "unique_id": key,
                "ds": i,
                "y": float((i + j) ** 2 % 31 + j),
                "available_at": i,
                "region": "east",
                "traffic": i % 7,
                "volume": j,
                "promo": i % 2,
                "known_at": i - 5,
            }
            for j, key in enumerate(["A", "B"])
            for i in range(max(j, start), stop)
        ]
    )


def _models():
    return {
        "ridge": pipeline.make_pipeline(
            preprocessing.StandardScaler(), linear_model.Ridge()
        ),
        "forest": ensemble.RandomForestRegressor(
            n_estimators=8, random_state=1
        ),
        "extra": ensemble.ExtraTreesRegressor(n_estimators=5, random_state=7),
    }


def _same(left, right, future=None):
    assert left.feature_names == right.feature_names
    assert left.checkpoint().equals(right.checkpoint())
    targets = left.predict(future)
    results = right.predict(future)
    assert targets.drop("prediction").equals(results.drop("prediction"))
    np.testing.assert_allclose(
        results["prediction"], targets["prediction"], atol=1e-11, rtol=1e-11
    )


@pytest.mark.parametrize("strategy", ["direct", "stacked", "recursive"])
def test_archive_round_trip(tmp_path, strategy):
    """Repeat predictions after reload, update, save, and reload again."""
    path = tmp_path / "fit.falak"
    change = lt.Combine(
        lt.Lag(1), lt.Offset(lt.RollingMean(3), 1), operator.sub
    )
    data = _panel(0, 39).with_columns(
        y=pl.when(pl.col("ds") < 36).then(pl.col("y"))
    )
    fitted = fit_polars(
        data,
        _models(),
        freq=1,
        horizon=[1, 3],
        strategy=strategy,
        lags=[1, 2],
        lag_transforms={1: [change]},
        groupby=["region"],
        group_lag_transforms={1: [lt.SeasonalRollingMean(2, 3)]},
        known=["promo"],
        past=["traffic"],
        static=["volume"],
        log1p=True,
        differences=[1, 2],
        scale="robust",
        max_history=24,
    )
    fitted.save(path)
    loaded = load_polars(path)
    _same(fitted, loaded)
    for model in (fitted, loaded):
        model.update(_panel(36, 38))
        with pytest.raises(ValueError, match="future"):
            model.predict()
    future = _panel(38, 41)
    _same(fitted, loaded, future)
    save_polars(loaded, path)
    _same(fitted, PolarsFitted.load(path), future)


def test_delayed_nanosecond_archive(tmp_path):
    """Keep exact publication times and continue to reject late plans."""
    path = tmp_path / "fit.falak"
    dates = ["ds", "available_at", "known_at"]
    panel = _panel().with_columns(
        (pl.col(*dates) * 100 + 1_700_000_000_000_000_037).cast(
            pl.Datetime("ns")
        )
    )
    fitted = fit_polars(
        panel,
        {"ridge": linear_model.Ridge()},
        horizon=2,
        lags=[1],
        known=["promo"],
        freq="100ns",
    )
    fitted.save(path)
    restored = load_polars(path)
    future = _panel(36, 38).with_columns(
        (pl.col(*dates) * 100 + 1_700_000_000_000_000_037).cast(
            pl.Datetime("ns")
        )
    )
    _same(fitted, restored, future)
    with pytest.raises(ValueError, match="known_at"):
        restored.predict(future.with_columns(known_at=pl.col("ds")))


@pytest.mark.parametrize(
    "options",
    [
        dict(rolling=[3], seasonal=[(2, 4)], quantiles=[0.25], expanding=True),
        dict(ewm=0.2, expanding=True, statistics=["min", "max"]),
        dict(lag_transforms={1: [lt.ExpandingMax()]}),
    ],
)
def test_subset_and_lag_state(tmp_path, options):
    """Restore subset restrictions, and stateful lag recipes."""
    path = tmp_path / "fit.falak"
    fitted = fit_polars(
        _panel(),
        {"linear": linear_model.LinearRegression()},
        horizon=[2, 4],
        freq=1,
        lags=[2],
        **options,
    ).subset(["A"])
    fitted.save(path)
    restored = load_polars(path)
    _same(fitted, restored)
    with pytest.raises(ValueError, match="new"):
        restored.transfer(_panel().filter(pl.col("unique_id") == "B"))


def _save(path):
    model = fit_polars(
        _panel(), _models(), freq=1, horizon=2, lags=[1], scale=True
    )
    model.save(path)
    metadata, payload = polars_archive.read(path)
    return json.loads(metadata), payload


@pytest.mark.parametrize(
    "field",
    ["first", "lengths", "names", "version", "history", "models", "operators"],
)
def test_malformed_archive(tmp_path, field):
    """Check forged archives even with a valid checksum."""
    path = tmp_path / "fit.falak"
    data, payload = _save(path)
    if field == "first":
        data["first"] = 37
    elif field == "lengths":
        data["lengths"] = [1, 2]
    elif field == "names":
        data["names"][0] = "unknown"
    elif field == "version":
        data["kind"] = "unknown"
    elif field == "history":
        data["history"]["available_at"][-1] = 36
    elif field == "models":
        data["models"]["ridge"][0]["nodes"] = -1
    else:
        data["plan"]["local"] = [[1, [{"operator": "exec"}]]]
    polars_archive.write(path, json.dumps(data).encode("ascii"), payload)
    with pytest.raises(ValueError, match="archive"):
        load_polars(path)


def test_corruption_and_overwrite(tmp_path):
    """A failed export leaves a previous file intact."""
    path = tmp_path / "fit.falak"
    _save(path)
    original = path.read_bytes()
    unsupported = fit_polars(
        _panel(),
        {"nearest": neighbors.KNeighborsRegressor()},
        horizon=1,
        freq=1,
        lags=[1],
    )
    with pytest.raises(ValueError, match="Unsupported"):
        unsupported.save(path, data_only=True)
    assert path.read_bytes() == original
    path.write_bytes(original[:-8])
    with pytest.raises(ValueError, match="archive"):
        load_polars(path)


def test_delayed_labels_and_partial_plan(tmp_path):
    """A late release stays hidden and partial plans still need more rows."""
    path = tmp_path / "fit.falak"
    panel = _panel(0, 37).with_columns(
        available_at=pl.col("ds") + 1,
        y=pl.when(pl.col("ds") < 36).then(pl.col("y")),
    )

    def fit(data):
        return fit_polars(
            data,
            {"ridge": linear_model.Ridge()},
            freq=1,
            horizon=2,
            lags=[2],
            known=["promo"],
        )

    fitted = fit(panel)
    fitted.save(path)
    restored = load_polars(path)
    with pytest.raises(ValueError, match="future"):
        restored.predict()
    future = _panel(36, 38)
    _same(fitted, restored, future)
    shifted = fit(
        panel.with_columns(
            y=pl.when(pl.col("ds") == 35).then(10000.0).otherwise("y")
        )
    )
    assert shifted.predict(future).equals(restored.predict(future))


@pytest.mark.parametrize("value", [np.nan, -1.0, 1e30])
def test_reject_invalid_tree_tables(tmp_path, value):
    """Reject nonfinite numbers and out-of-range splits with valid hashes."""
    path = tmp_path / "fit.falak"
    data, payload = _save(path)
    values = np.frombuffer(payload, dtype="<f8").copy()
    # Two direct linear models precede the first forest.
    values[2 * 3 * len(data["names"])] = value
    polars_archive.write(
        path, json.dumps(data).encode("ascii"), values.tobytes()
    )
    with pytest.raises(ValueError, match="archive"):
        load_polars(path)
