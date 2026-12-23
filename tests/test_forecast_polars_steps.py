# SPDX-License-Identifier: SUL-1.0
"""Check ordered target transformations across native Polars workflows."""

import json

import numpy as np
import pytest
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

from falak_ml.forecast import polars_archive
from falak_ml.forecast.polars_cv import polars_cv
from falak_ml.forecast.polars_persistence import load_polars
from falak_ml.forecast.polars_preprocess import preprocess_polars
from falak_ml.forecast.polars_run import fit_polars, polars_run

pl = pytest.importorskip("polars")


def _data(start=0, end=24, name="A", rate=1):
    dates = np.arange(start, end)
    return pl.DataFrame(
        {"unique_id": [name] * len(dates), "ds": dates, "y": dates * rate}
    )


def _options():
    return dict(
        freq=1,
        lags=(1,),
        horizon=(1, 3),
        target_transforms=[("difference", 1), "log1p", StandardScaler()],
    )


def _zero():
    return {"zero": DummyRegressor(strategy="constant", constant=0)}


@pytest.mark.parametrize("strategy", ["recursive", "direct", "stacked"])
def test_differences_before_global(strategy):
    """Restore original units after differencing, log and pooled scaling."""
    panel = pl.concat([_data(), _data(name="B", rate=7)])
    options = _options()
    prepared = preprocess_polars(panel.lazy(), strategy=strategy, **options)
    training = prepared.to_frame()
    np.testing.assert_allclose(
        training["y"], np.where(training["unique_id"] == "A", -1, 1)
    )
    assert not hasattr(options["target_transforms"][-1], "mean_")
    fitted = prepared.fit(_zero(), fitted=True)
    for rows in (fitted.fitted_values(), fitted.predict()):
        rate = np.where(rows["unique_id"] == "A", 1, 7)
        # A zero in transformed units means expm1((ln2+ln8)/2) = 3.
        anchor = (rows["origin"].to_numpy() - 1) * rate
        expected = anchor + rows["horizon"].to_numpy() * 3
        np.testing.assert_allclose(rows["prediction"], expected)
    np.testing.assert_allclose(
        fitted.subset(["B"]).predict()["prediction"], [164, 170]
    )


def test_plain_lags_are_differences():
    """Accept the same integers as the steps of a pandas transform."""
    expected = fit_polars(_data(), _zero(), **_options()).predict()
    options = _options()
    options["target_transforms"][0] = np.int64(1)
    fitted = fit_polars(_data(), _zero(), **options)
    assert fitted.differences == (1,)
    assert fitted.predict().equals(expected)


def test_mean_absolute_scale_counts_losses_as_size(tmp_path):
    """The same scale as a step and as an option, also in a reopened file."""
    data = _data(end=4).with_columns(y=pl.Series([1, -3, 0, 4]))
    ones = {"one": DummyRegressor(strategy="constant", constant=1)}
    for options in ({"target_transforms": ["mean_abs"]}, {"scale": "mean_abs"}):
        fitted = fit_polars(data, ones, freq=1, horizon=1, lags=(1,), **options)
        assert fitted.predict()["prediction"].to_list() == [2]
        path = tmp_path / next(iter(options))
        fitted.save(path)
        restored = load_polars(path, trusted=True)
        assert restored.predict().equals(fitted.predict())


def test_update_and_transfer():
    """Keep fitted global parameters while refreshing the anchors."""
    fitted = fit_polars(_data(), _zero(), **_options())
    fitted.update(_data(24, 27, rate=4))
    other = fitted.transfer(_data(end=27, name="B", rate=8))
    np.testing.assert_allclose(fitted.predict()["prediction"], [105, 107])
    np.testing.assert_allclose(other.predict()["prediction"], [209, 211])


@pytest.mark.parametrize(
    "steps",
    [
        [],
        "log1p",
        [None],
        [("bad", 1)],
        [("difference", 0)],
        [0],
        [-7],
        [True],
        ["other"],
        ["standard", "robust"],
        [StandardScaler(), StandardScaler()],
        ["log1p", "boxcox"],
        [object()],
    ],
)
def test_reject_invalid_steps(steps):
    """Fail early for malformed or ambiguous transformations."""
    with pytest.raises(ValueError):
        fit_polars(_data(), freq=1, horizon=2, target_transforms=steps)


@pytest.mark.parametrize(
    "options",
    [
        {"global_transformer": StandardScaler()},
        {"scale": True},
        {"log1p": True},
        {"differences": 1},
        {"differences": "auto"},
        {"boxcox": True},
    ],
)
def test_reject_conflicts(options):
    """Require a single source for the transformation order."""
    with pytest.raises(ValueError, match="target_transforms"):
        fit_polars(_data(), **_options(), **options)


@pytest.mark.parametrize(
    "bad", [[], "scale", ["difference"], ["global", "log1p", False]]
)
def test_portable_order_and_validation(tmp_path, bad):
    """Read typed arrays and reject an order incompatible with its stages."""
    model = fit_polars(_data(), **_options())
    path = tmp_path / "ordered.falak"
    model.save(path)
    assert load_polars(path).predict().equals(model.predict())
    block, payload = polars_archive.read(path)
    meta = json.loads(block)
    meta["plan"]["targets"]["order"] = bad
    polars_archive.write(path, json.dumps(meta).encode("ascii"), payload)
    with pytest.raises(ValueError, match="archive"):
        load_polars(path)


def test_recursive_original_scale_hook():
    """Editing a level updates its transformed difference and its anchor."""
    increments = np.tile([1, 7], 12)
    data = _data().with_columns(y=pl.Series(np.cumsum(increments)))
    panel = pl.concat([data, data.with_columns(unique_id=pl.lit("B"))])
    model = fit_polars(
        panel,
        {"linear": LinearRegression()},
        strategy="recursive",
        **_options(),
    )

    def adjust(rows):
        return rows.with_columns(
            prediction=pl.when(
                (pl.col("unique_id") == "B") & (pl.col("horizon") == 1)
            )
            .then(99)
            .otherwise(pl.col("prediction"))
        )

    # In log units the lag-one regression alternates between log(2) and
    # log(8). An edited increment of 3 lands exactly on its fixed point.
    forecast = model.predict(after_predict=adjust)
    np.testing.assert_allclose(forecast["prediction"], [97, 105, 99, 105])
    np.testing.assert_allclose(
        model.predict()["prediction"], [97, 105, 97, 105]
    )


def test_unreleased_changes_and_refits():
    """Fit differences with both terms available strictly before issue."""
    ds = pl.col("ds")
    data = _data(end=14).with_columns(
        available_at=pl.when(ds == 7).then(10).otherwise(ds), y=ds * ds
    )
    options = dict(
        models=_zero(),
        horizon=1,
        freq=1,
        lags=(2,),
        target_transforms=[("difference", 2), StandardScaler()],
        windows=4,
        refit=2,
    )
    # The first fit excludes differences ending at 7 and 9. The mean
    # stays fixed in the second fold although the anchors have moved.
    first = np.mean(4 * np.array([2, 3, 4, 5, 6, 8]) - 4)
    second = np.mean(4 * np.arange(2, 12) - 4)
    expected = np.arange(8, 12) ** 2 + [first, first, second, second]
    result = polars_run(data, **options)
    np.testing.assert_allclose(result.backtest["prediction"], expected)
    cv = polars_cv(data, **options)
    np.testing.assert_allclose(cv["prediction"], expected)


def test_interleaved_differences_and_scales(tmp_path):
    """Two layers of deltas integrate separately around a local scaler."""
    data = _data().with_columns(y=pl.col("ds") ** 2)
    options = _options()
    options["target_transforms"] = [
        ("difference", 1),
        "standard",
        ("difference", 2),
        StandardScaler(),
    ]
    model = fit_polars(
        data,
        {"linear": LinearRegression()},
        freeze_scale=True,
        fitted=True,
        **options,
    )
    fitted = model.fitted_values()
    np.testing.assert_allclose(fitted["prediction"], fitted["actual"])
    np.testing.assert_allclose(model.predict()["prediction"], [24**2, 26**2])
    path = tmp_path / "twice.falak"
    model.save(path)
    restored = load_polars(path)
    restored.update(_data(24, 27).with_columns(y=pl.col("ds") ** 2))
    np.testing.assert_allclose(restored.predict()["prediction"], [27**2, 29**2])


def test_difference_then_boxcox():
    """Zero in Box-Cox units adds a geometric mean on the original scale."""
    data = _data().with_columns(y=pl.col("ds") ** 2)
    options = _options()
    options["target_transforms"] = [("difference", 1), "boxcox"]
    model = fit_polars(data, _zero(), **options)
    expected = np.exp(np.log(np.diff(np.arange(24) ** 2)).mean())
    np.testing.assert_allclose(
        model.predict()["prediction"], 23**2 + expected * np.array([1, 3])
    )
