# SPDX-License-Identifier: SUL-1.0
"""Check automatic difference selection in the native Polars workflow."""

import numpy as np
import pytest
from sklearn.dummy import DummyRegressor

from falak_ml.forecast.polars_cv import polars_cv
from falak_ml.forecast.polars_persistence import load_polars
from falak_ml.forecast.polars_preprocess import preprocess_polars
from falak_ml.forecast.polars_run import fit_polars, polars_run

pl = pytest.importorskip("polars")


def _series(power=1, *, start=0, stop=24, name="A"):
    ds = np.arange(start, stop)
    return pl.DataFrame(
        {"unique_id": [name] * len(ds), "ds": ds, "y": (ds + 1.0) ** power}
    )


def _options():
    return dict(
        horizon=(1, 3), freq=1, lags=(1,), differences="auto", season_length=4
    )


@pytest.mark.parametrize("power,expected", [(0, ()), (1, (4,)), (2, (4, 1))])
@pytest.mark.parametrize("strategy", ["recursive", "direct", "stacked"])
def test_manual_match(power, expected, strategy):
    """Check seasonal and first differences on polynomial trends."""
    data = _series(power)
    options = _options()
    fit = fit_polars(data.lazy(), strategy=strategy, **options)
    assert fit.differences == expected
    options.pop("season_length")
    options["differences"] = expected
    fixed = fit_polars(data, strategy=strategy, **options)
    assert fit.predict().equals(fixed.predict())
    np.testing.assert_allclose(
        fit.predict()["prediction"], np.array([25.0, 27.0]) ** power
    )


def test_panel_vote():
    """Require a strict majority, even with different start dates."""
    data = pl.concat([_series(), _series(0, start=2, name="B")])
    options = _options()
    assert not fit_polars(data, **options).differences
    panel = pl.concat([data, _series(start=1, name="C")])
    prepared = preprocess_polars(panel.lazy(), **options)
    assert prepared.differences == (4,)
    assert (
        prepared.fit().predict().equals(fit_polars(panel, **options).predict())
    )


def test_release_and_refit():
    """A label released at the origin must wait, as must skipped refits."""
    panel = _series(stop=14).with_columns(
        available_at=pl.when(pl.col("ds") == 9).then(10).otherwise(pl.col("ds"))
    )
    options = dict(
        models={"zero": DummyRegressor(strategy="constant", constant=0)},
        horizon=1,
        freq=1,
        lags=(2,),
        differences="auto",
        windows=4,
        refit=2,
    )
    result = polars_run(panel, **options)
    assert result.fitted.differences == (1,)
    np.testing.assert_allclose(result.backtest["prediction"], [0, 0, 12, 13])
    panel = panel.with_columns(
        y=pl.when(pl.col("ds") == 9).then(500.0).otherwise(pl.col("y"))
    )
    changed = polars_cv(panel, **options)
    np.testing.assert_allclose(changed["prediction"], [0, 0, 0, 0])


def test_save_update_transfer(tmp_path):
    """Persist the actual lags and retain them on different series."""
    fit = fit_polars(_series(2), **_options())
    path = tmp_path / "forecast.falak"
    fit.save(path)
    loaded = load_polars(path)
    assert loaded.differences == (4, 1)
    for model in (fit, loaded):
        model.update(_series(2, start=24, stop=26))
        moved = model.transfer(_series(0, stop=26, name="C"))
        assert moved.differences == (4, 1)
    assert fit.predict().equals(loaded.predict())
    np.testing.assert_allclose(loaded.predict()["prediction"], [729.0, 841.0])


def test_short_history():
    """Skip unsuitable seasonal lags and cap the selection history."""
    assert not fit_polars(_series(), max_history=7, **_options()).differences
    options = _options()
    options["season_length"] = 10000
    assert fit_polars(_series(), **options).differences == (1,)


@pytest.mark.parametrize("season", [0, -1, 1.3, True])
def test_invalid_season(season):
    """Reject ambiguous or invalid season settings before fitting."""
    for differences in ("auto", (1,)):
        with pytest.raises(ValueError, match="season_length"):
            fit_polars(
                _series(),
                freq=1,
                horizon=1,
                differences=differences,
                season_length=season,
            )
