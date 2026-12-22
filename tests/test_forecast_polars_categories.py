# SPDX-License-Identifier: SUL-1.0
"""Regression and release-time checks for native Polars category encoding."""

import json

import numpy as np
import pytest

from falak_ml.forecast import polars_archive
from falak_ml.forecast.polars_categories import (
    CategoricalPolars,
    categorical_polars_cv,
    fit_categorical_polars,
)
from falak_ml.forecast.polars_run import fit_polars

pl = pytest.importorskip("polars")


def _panel(size=32):
    return pl.DataFrame(
        {
            "unique_id": ["a"] * size,
            "ds": range(size),
            "known_at": [-1] * size,
            "promo": ["sale" if i % 2 else "full" for i in range(size)],
            "weather": [i % 3 for i in range(size)],
            "district": ["east"] * size,
            "y": [i / 9 + 4 * (i % 2) - i % 3 for i in range(size)],
        }
    )


def _options():
    return {
        "freq": 1,
        "horizon": (1, 3),
        "categorical": ("promo", "weather", "district"),
        "known": ("promo",),
        "past": ("weather",),
        "static": ("district",),
        "known_by_horizon": {3: ()},
        "lags": (1, 2),
    }


def _future(model, label="sale"):
    return model.make_future_dataframe().with_columns(
        promo=pl.lit(label), known_at=pl.lit(0)
    )


def _manual(frame):
    return frame.with_columns(
        full=(pl.col("promo") == "full").cast(pl.Float64),
        sale=(pl.col("promo") == "sale").cast(pl.Float64),
        other=(~pl.col("promo").is_in(["full", "sale"])).cast(pl.Float64),
        rain=(pl.col("weather") == 0).cast(pl.Float64),
        sun=(pl.col("weather") == 1).cast(pl.Float64),
        snow=(pl.col("weather") == 2).cast(pl.Float64),
        unreported=pl.lit(0.0),
        east=pl.lit(1.0),
        unknown=pl.lit(0.0),
    )


@pytest.mark.parametrize("strategy", ["direct", "stacked"])
def test_matches_numeric_features_and_exclusions(strategy):
    """Manually encoded training, unseen labels and sparse lead exclusions."""
    source = _panel()
    model = fit_categorical_polars(
        source.reverse().lazy(), strategy=strategy, **_options()
    )
    assert model.categories == {
        "promo": ("full", "sale"),
        "district": ("east",),
        "weather": ("0", "1", "2"),
    }
    baseline = fit_polars(
        _manual(source),
        freq=1,
        horizon=(1, 3),
        lags=(1, 2),
        strategy=strategy,
        known=("full", "sale", "other"),
        known_by_horizon={3: ()},
        past=("rain", "sun", "snow", "unreported"),
        static=("east", "unknown"),
    )
    one, three = [], []
    for label in ("full", "sale", "flash"):
        future = _future(model, label)
        forecast = model.predict(future)
        expected = baseline.predict(
            _manual(future.with_columns(weather=pl.lit(0)))
        )
        np.testing.assert_allclose(
            forecast["prediction"], expected["prediction"]
        )
        one.append(forecast["prediction"][0])
        three.append(forecast["prediction"][1])
    assert one[1] > one[0]
    np.testing.assert_allclose(three, three[0])
    with pytest.raises(ValueError):
        model.predict(_future(model).with_columns(known_at=pl.lit(32)))
    with pytest.raises(ValueError, match="collision"):
        model.predict(
            _future(model).drop("promo").with_columns(_cat_promo_0=pl.lit(1))
        )


def test_training_boundary_and_refit():
    """New future labels enter the vocabulary only at a subsequent refit."""
    args = dict(
        freq=1,
        horizon=1,
        lags=(1,),
        known=("promo",),
        categorical=("promo",),
        max_categories=1,
    )
    data = _panel().with_columns(
        promo=pl.when(pl.col("ds") >= 29)
        .then(pl.lit("new"))
        .otherwise(pl.lit("old"))
    )
    frozen = categorical_polars_cv(data, windows=3, refit=False, **args)
    model = fit_categorical_polars(data.head(29), **args)
    for step, expected in zip(range(29, 32), frozen["prediction"]):
        future = data.slice(step, 1)
        assert model.predict(future)["prediction"][0] == pytest.approx(expected)
        model.update(future)
        assert model.categories == {"promo": ("old",)}
    with pytest.raises(ValueError, match="exceeds max_categories"):
        categorical_polars_cv(data, windows=3, refit=2, **args)


def test_backtest_gap_and_diagnostics():
    """Fold origins, interval support and references use original labels."""
    args = _options()
    args["known_by_horizon"] = {4: ()}
    result = categorical_polars_cv(
        _panel(),
        windows=3,
        refit=2,
        gap=1,
        fitted=True,
        include_reference=True,
        level=0.5,
        **args,
    )
    assert result.fitted["fold_origin"].n_unique() == 2
    assert set(result.predictions["horizon"]) == {2, 4}
    assert {"lower", "upper", "reference"}.issubset(result.predictions.columns)


def test_roundtrip_and_reuse(tmp_path):
    """The original vocabulary and active context survive an archive reload."""
    source = _panel()
    path = tmp_path / "data.parquet"
    source.head(29).write_parquet(path)
    model = fit_categorical_polars(path, fitted=True, **_options())
    assert model.fitted_values().height > 0
    model.update(source.tail(3).with_columns(weather=pl.lit(7)))
    original = model.predict(_future(model))
    archive = tmp_path / "model.falak"
    model.save(archive)
    restored = CategoricalPolars.load(archive)
    assert restored.categories == model.categories
    assert restored.predict(_future(model)).equals(original)
    corrected = restored.replace_history(source)
    fresh = restored.transfer(source.with_columns(unique_id=pl.lit("b")))
    assert fresh.predict(_future(fresh))["prediction"].equals(
        corrected.predict(_future(corrected))["prediction"]
    )
    with pytest.raises(ValueError, match="Unseen static"):
        restored.transfer(
            source.with_columns(unique_id=pl.lit("b"), district=pl.lit("south"))
        )
    assert restored.predict(_future(model)).equals(original)

    block, payload = polars_archive.read(archive)
    metadata = polars_archive.decode(block)
    metadata["categorical"]["levels"]["promo"].append("zzz")
    polars_archive.write(archive, json.dumps(metadata).encode("ascii"), payload)
    with pytest.raises(ValueError, match="indicator names"):
        CategoricalPolars.load(archive)


@pytest.mark.parametrize("field", ["known", "past", "static"])
def test_labels_point_to_categorical(field):
    """The plain fit names the option, and following it works."""
    data = _panel().with_columns(y=pl.when(pl.col("ds") < 31).then("y"))
    options = {"horizon": 1, "freq": 1, "lags": (1, 2), field: ("district",)}
    for dtype in (pl.String, pl.Categorical):
        labelled = data.with_columns(pl.col("district").cast(dtype))
        with pytest.raises(ValueError, match="district .* in categorical too"):
            fit_polars(labelled, **options)
    model = fit_categorical_polars(data, categorical=("district",), **options)
    assert model.predict().height == 1


def test_no_advice_on_labels_elsewhere():
    """Text in y or in the weights and infinite numbers aren't labels."""
    data = _panel().with_columns(weight=pl.lit("full"), size=np.inf)
    options = {"horizon": 1, "freq": 1, "lags": (1, 2)}
    with pytest.raises(ValueError, match="^size .* finite numeric values$"):
        fit_polars(data, past=("size",), **options)
    with pytest.raises(ValueError, match="^y requires finite numeric values$"):
        fit_polars(data.with_columns(y="weight"), **options)
    with pytest.raises(ValueError, match="^weight .* finite numeric values$"):
        fit_polars(data, sample_weight="weight", **options)


@pytest.mark.parametrize(
    "category",
    [[], ["foo"], ["district", "district"], "district", ["y"], [["district"]]],
)
def test_invalid_columns(category):
    """Require nonempty selections of named source features."""
    args = _options()
    args["categorical"] = category
    with pytest.raises(ValueError, match="categorical"):
        fit_categorical_polars(_panel(), **args)


def test_validate_source():
    """Labels should encode unambiguously and never mask static variation."""
    with pytest.raises(ValueError, match="collision"):
        fit_categorical_polars(
            _panel().with_columns(_cat_promo_0=pl.lit(0)), **_options()
        )
    with pytest.raises(ValueError, match="strings or integers"):
        fit_categorical_polars(
            _panel().with_columns(promo=pl.lit(0.5)), **_options()
        )
    with pytest.raises(ValueError, match="nonempty"):
        fit_categorical_polars(
            _panel().with_columns(promo=pl.lit("  ")), **_options()
        )
    with pytest.raises(ValueError, match="static|Static"):
        fit_categorical_polars(
            _panel().with_columns(district=pl.col("promo")), **_options()
        )


def test_release_boundary_and_cv_archive_validation(tmp_path):
    """Labels in rows released on the fit origin stay outside the schema."""
    history = _panel().with_columns(
        available_at=pl.col("ds") + 1,
        promo=pl.when(pl.col("ds") == 31)
        .then(pl.lit("new"))
        .otherwise(pl.lit("same")),
    )
    args = dict(
        freq=1,
        horizon=1,
        lags=(2,),
        known=("promo",),
        categorical=("promo",),
        max_categories=1,
    )
    model = fit_categorical_polars(history, **args)
    assert model.categories == {"promo": ("same",)}
    with pytest.raises(ValueError, match="max_categories"):
        fit_categorical_polars(history.drop("available_at"), **args)
    with pytest.raises(ValueError, match="boolean"):
        categorical_polars_cv(history, windows=2, fitted=1, **args)
    with pytest.raises(ValueError, match="gap"):
        categorical_polars_cv(history, windows=2, gap=-1, **args)
    with pytest.raises(ValueError, match="Missing known_at"):
        fit_categorical_polars(history.drop("known_at"), **args)
    malformed = tmp_path / "wrong.falak"
    malformed.write_bytes(b"broken")
    with pytest.raises(ValueError, match="archive"):
        CategoricalPolars.load(malformed)


def test_partition_and_history_limits():
    """An active series subset keeps schema learned in its fit window."""
    history = _panel().with_columns(
        weather=pl.when(pl.col("ds") < 12)
        .then(pl.lit("old"))
        .otherwise(pl.lit("current")),
    )
    panel = pl.concat(
        [
            history,
            history.with_columns(
                unique_id=pl.lit("b"), district=pl.lit("west")
            ),
        ]
    )
    model = fit_categorical_polars(panel, max_history=20, **_options())
    assert model.categories["weather"] == ("current",)
    subset = model.subset(["a"])
    assert subset.categories == model.categories
    expected = model.predict(_future(model)).filter(pl.col("unique_id") == "a")
    np.testing.assert_allclose(
        subset.predict(_future(subset))["prediction"], expected["prediction"]
    )
