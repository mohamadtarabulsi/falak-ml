# SPDX-License-Identifier: SUL-1.0
"""Published models batch every series and reload from their ID and commit."""

import pickle

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import _checkpoint_forecast
from falak_ml.forecast import _chronos_source
from falak_ml.forecast import _pretrained_presets
from falak_ml.forecast import _local_recipes
from falak_ml.forecast import hub

_ID = "amazon/chronos-3-tiny"


class _Provider:
    """Repeats the last value and records the length of each request."""

    quantiles = [index / 10 for index in range(1, 10)]
    model_context_length = 64
    model_prediction_length = 32

    def __init__(self):
        self.lengths = []
        self.targets = []

    def predict_quantiles(self, items, *, prediction_length, **options):
        """Spreads the requested levels evenly around the last value."""
        torch = pytest.importorskip("torch")
        self.lengths.append([len(item["target"]) for item in items])
        self.targets.append([item["target"] for item in items])
        offsets = torch.tensor(options["quantile_levels"]) - 0.5
        offsets += 0.25 * options["cross_learning"]
        return [
            (offsets + float(item["target"][-1])).repeat(
                1, prediction_length, 1
            )
            for item in items
        ], None


@pytest.fixture(name="provider")
def _provider(monkeypatch):
    provider = _Provider()
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(_chronos_source, "dependencies", lambda: (None, torch))
    monkeypatch.setattr(
        _chronos_source, "load", lambda *_, **__: ("Chronos3Pipeline", provider)
    )
    return provider


def _rows(**sizes):
    dates = pd.date_range("2025-01-01", periods=max(sizes.values()))
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "unique_id": name,
                    "ds": dates[-size:],
                    "y": np.arange(size, dtype=float) + 100 * index,
                }
            )
            for index, (name, size) in enumerate(sizes.items())
        ],
        ignore_index=True,
    )


def test_save_and_reload(provider, tmp_path):
    """Archives keep the ID and commit without weights or trusted code."""
    data = _rows(long=40, short=25)
    predictor = forecast.Predictor(3).fit(
        data,
        {
            "naive": forecast.model("naive"),
            "chronos": forecast.hub_model("chronos", _ID),
        },
        windows=2,
    )
    # One call per date covers both series, at their own lengths.
    assert provider.lengths[:2] == [[34, 19], [37, 22]]
    expected = predictor.predict(model="chronos")
    assert expected["prediction"].tolist() == [39.0] * 3 + [124.0] * 3
    path = tmp_path / "saved.zip"
    predictor.save(path, data_only=True)
    restored = forecast.Predictor.load(path)
    pd.testing.assert_frame_equal(restored.predict(model="chronos"), expected)


def test_one_copy_of_the_weights(monkeypatch):
    """A median and a quantile recipe load the same checkpoint once."""
    torch = pytest.importorskip("torch")
    loads = []

    def load(_, checkpoint, *args, **options):
        del args, options
        loads.append(checkpoint)
        return "Chronos3Pipeline", _Provider()

    monkeypatch.setattr(_chronos_source, "dependencies", lambda: (None, torch))
    monkeypatch.setattr(_chronos_source, "load", load)
    history = _rows(a=30)
    future = pd.DataFrame({"unique_id": ["a"], "ds": ["2025-01-31"]})
    future["ds"] = pd.to_datetime(future["ds"])
    recipes = [
        forecast.hub_model("chronos", _ID, quantiles=quantiles)
        for quantiles in (None, (0.1, 0.9))
    ]
    for recipe in recipes:
        recipe(history, future, freq="D")
    assert loads == [_ID]


def test_average_of_both_passes(provider):
    """Averages separate and shared forecasts. One series needs one pass."""
    model = forecast.hub_model("chronos", _ID, cross_learning="both")
    history = _rows(a=30, b=20)
    future = pd.DataFrame(
        {"unique_id": ["a", "b"], "ds": [pd.Timestamp("2025-01-31")] * 2}
    )
    result = model(history, future, freq="D")["prediction"]
    assert result.tolist() == [29.125, 119.125]
    assert len(provider.lengths) == 2
    single = model(history.head(30), future.head(1), freq="D")["prediction"]
    assert single.tolist() == [29.0] and len(provider.lengths) == 3
    with pytest.raises(ValueError, match="or 'both'"):
        forecast.hub_model("chronos", _ID, cross_learning="all")


def test_quantile_archive(provider, tmp_path):
    """The distribution search stores the same reference."""
    model = forecast.hub_model("chronos", _ID, quantiles=[0.9, 0.1, 0.5])
    result = forecast.auto_quantiles(
        _rows(a=40, b=25),
        {"chronos": model},
        horizon=2,
        windows=2,
        prefer="chronos",
    )
    assert provider.lengths[0] == [36, 21]
    path = tmp_path / "quantiles.zip"
    result.save(path, data_only=True)
    restored = forecast.AutoQuantiles.load(path)
    pd.testing.assert_frame_equal(
        restored.predict_quantiles(), result.predict_quantiles()
    )
    # The preference is stored. Compacting to other models forgets it.
    assert restored.refresh(_rows(a=40, b=25)).selected_model == "chronos"


def test_recipe_settings():
    """The recipe pins a commit and never carries weights."""
    model = forecast.hub_model("chronos", _ID, cross_learning=True)
    options = model.descriptor()
    assert options["revision"] == _chronos_source.REVISIONS[_ID]
    assert model.joint and _local_recipes.requires_panel(model)
    copy = pickle.loads(pickle.dumps(model))
    assert copy.descriptor() == options and "_predict" not in vars(copy)
    encoded = _local_recipes.encode(model)
    assert _local_recipes.encode(_local_recipes.decode(encoded)) == encoded
    toto = forecast.hub_model("toto", "Datadog/Toto-2.0-22m")
    assert not toto.joint and isinstance(toto, hub.HubModel)
    tirex = forecast.hub_model("tirex2", "NX-AI/TiRex-2", joint=True)
    encoded = _local_recipes.encode(tirex)
    assert _local_recipes.decode(encoded).descriptor() == tirex.descriptor()
    with pytest.raises(ValueError, match="family"):
        forecast.hub_model("other", _ID)
    with pytest.raises(ValueError, match="model ID"):
        forecast.hub_model("chronos", "someone/else")
    with pytest.raises(TypeError, match="window"):
        forecast.hub_model("chronos", _ID, window=3)


def test_groups_equal_lengths():
    """Models for aligned panels see one length at a time, in input order."""
    calls = []

    def model(history, future, *, freq):
        calls.append(history.groupby("unique_id").size().tolist())
        assert freq == "D" and len(history.attrs["forecast_releases"]) == len(
            history
        )
        last = history.groupby("unique_id")["y"].last()
        return future.assign(prediction=future["unique_id"].map(last))

    data = _rows(a=6, b=4, c=6)
    data.attrs["forecast_releases"] = tuple(data["ds"])
    future = pd.DataFrame(
        {
            "unique_id": ["b", "a", "c", "b", "a", "c"],
            "ds": pd.to_datetime(["2025-01-07"] * 3 + ["2025-01-08"] * 3),
        },
        index=[5, 3, 1, 0, 2, 4],
    )
    result = _checkpoint_forecast.by_length(model, data, future, "D")
    assert sorted(calls) == [[4], [6, 6]]
    assert result.index.equals(future.index)
    assert result["prediction"].tolist() == [103.0, 5.0, 205.0] * 2


def test_point_presets(provider):
    """Pretrained presets extend the baselines or every quality candidate."""
    data = _rows(a=40, b=30)
    predictor = forecast.Predictor(2)
    small = predictor.candidates(data, preset="pretrained")
    assert set(small) == {"naive", "seasonal", "chronos"}
    large = predictor.candidates(
        data, preset="pretrained_ensemble", exclude=["naive"]
    )
    quality = predictor.candidates(data, preset="high_quality")
    assert set(large) == set(quality) - {"naive"} | {"chronos"}
    assert not provider.lengths
    assert not small["chronos"].descriptor()["covariates"]
    assert small["chronos"].joint
    fitted = predictor.fit(data, preset="pretrained", windows=2)
    assert set(fitted.leaderboard()["model"]) >= set(small)
    # One series has nothing to share, and separate dates cannot be joint.
    single = predictor.candidates(_rows(a=40), preset="pretrained")
    assert not single["chronos"].joint
    dates = pd.DataFrame(
        {
            "unique_id": ["a", "b"],
            "origin": pd.to_datetime(["2025-02-05", "2025-02-07"]),
        }
    )
    separate = predictor.candidates(data, preset="pretrained", cutoffs=dates)
    assert not separate["chronos"].joint
    weighted = forecast.Predictor(2, sample_weight="w")
    with pytest.raises(ValueError, match="Pretrained candidates"):
        weighted.candidates(data.assign(w=1.0), preset="pretrained")


def test_quantile_preset(provider):
    """The distribution preset uses known inputs and automatic windows."""
    data = _rows(a=40, b=30)
    result = forecast.Predictor(2).fit_quantiles(data, preset="pretrained")
    assert set(result.leaderboard["model"]) == {
        "chronos",
        "seasonal_naive",
        "quantile_ensemble",
    }
    assert result.validation["origin"].nunique() == 5
    assert provider.lengths[0] == [30, 20]


@pytest.mark.parametrize("gpu, size", [(False, "base"), (True, "large")])
def test_best_presets(provider, monkeypatch, gpu, size):
    """The top setting reads a panel once and picks its own dates."""
    monkeypatch.setattr(_pretrained_presets, "_on_gpu", lambda: gpu)
    monkeypatch.setattr(_pretrained_presets, "available", lambda: True)
    monkeypatch.setattr(hub.HubModel, "_names", ["cpu"])
    data = _rows(a=40, b=30)
    predictor = forecast.Predictor(2)
    lineup = predictor.candidates(data, preset="best")
    options = lineup["chronos"].descriptor()
    assert options.get("devices", 1) == ("all" if gpu else 1)
    assert options["checkpoint"] == f"amazon/chronos-3-{size}"
    assert options["cross_learning"] is True and options["fast"] is True
    quality = predictor.candidates(data, preset="best_quality")
    assert set(lineup) == {"chronos", *quality}
    names = ["auto_ets", "dynamic_theta", "extra_trees", "hist_boosting"]
    fitted = predictor.fit(
        data, preset="best", exclude=[*names, "direct_hist_boosting"]
    )
    assert fitted.validation_predictions()["origin"].nunique() == 5
    ranges = predictor.fit_quantiles(data, preset="best", windows=3)
    assert set(ranges.leaderboard["model"]) == {
        "seasonal_naive",
        "theta",
        "ets",
        "direct",
        "masked",
        "chronos",
        "quantile_ensemble",
    }
    assert provider.lengths[-1] == [40, 30]


def test_best_presets_without_the_extra(monkeypatch):
    """Without the library, or with row weights, trained models remain."""
    monkeypatch.setattr(_pretrained_presets, "available", lambda: False)
    data = _rows(a=40, b=30)
    predictor = forecast.Predictor(2)
    quality = predictor.candidates(data, preset="best_quality")
    assert set(predictor.candidates(data, preset="best")) == set(quality)
    ranges = predictor.fit_quantiles(data, preset="best", windows=2)
    assert "chronos" not in set(ranges.leaderboard["model"])
    monkeypatch.setattr(_pretrained_presets, "available", lambda: True)
    weighted = forecast.Predictor(2, sample_weight="w")
    data["w"] = 1.0
    assert "chronos" not in weighted.candidates(data, preset="best")
    with pytest.raises(ValueError, match="Pretrained presets"):
        weighted.fit_quantiles(data, preset="best")


def test_preset_sizes():
    """Each setting names the weights it will download."""
    sizes = {
        name: _pretrained_presets.model(name, 2).descriptor()["checkpoint"]
        for name in ("pretrained_fast", "pretrained", "pretrained_ensemble")
    }
    assert [size.rsplit("-", 1)[1] for size in sizes.values()] == [
        "mini",
        "small",
        "small",
    ]


def test_presets_read_series_with_inputs_alone():
    """Series share a reading only if no inputs explain them."""
    shared = [
        _pretrained_presets.model(
            "pretrained", series, covariates=inputs
        ).descriptor()["cross_learning"]
        for series, inputs in [(2, False), (2, True), (1, False)]
    ]
    assert shared == [True, False, False]


@pytest.mark.parametrize(
    ("size", "calibration", "windows"), [(40, 0, 5), (12, 0, 4), (50, 18, 5)]
)
def test_automatic_quantile_windows(size, calibration, windows):
    """Origins used for calibration come out of the same history."""
    native = {"last": forecast.baseline_quantiles("naive", quantiles=[0.5])}
    points = {"last": forecast.model("naive")}
    result = forecast.auto_quantiles(
        _rows(a=size),
        {} if calibration else native,
        horizon=2,
        point_models=points if calibration else None,
        calibration_windows=calibration or 9,
        quantiles=[0.5],
        ensemble=False,
    )
    assert result.validation["origin"].nunique() == windows


def test_high_quality_takes_a_pretrained_model_on_request(provider):
    """The option equals the preset that always includes the model."""
    data = _rows(a=40, b=30)
    predictor = forecast.Predictor(2)
    plain = predictor.candidates(data, preset="high_quality")
    option = predictor.candidates(data, preset="high_quality", pretrained=True)
    preset = predictor.candidates(data, preset="pretrained_ensemble")
    assert "chronos" not in plain
    assert set(option) == {"chronos", *plain} == set(preset)
    small = option["chronos"].descriptor()
    assert small == preset["chronos"].descriptor()
    assert small["checkpoint"] == "amazon/chronos-3-small"
    lineup = dict(exclude=sorted({*plain} - {"naive"}), windows=3)
    fitted = predictor.fit(
        data, preset="high_quality", pretrained=True, **lineup
    )
    assert set(fitted.leaderboard()["model"]) >= {"chronos", "naive"}
    late = data[(data["unique_id"] == "a") | (data["ds"] < data["ds"].max())]
    staggered = forecast.StaggeredPredictor(predictor).fit(
        late, preset="high_quality", pretrained=True, **lineup
    )
    assert "chronos" in set(staggered.leaderboard()["model"])
    assert provider.lengths


@pytest.mark.parametrize("preset", [None, "fast", "best", "best_quality"])
def test_the_pretrained_option_names_its_preset(preset):
    """Other presets have names of their own for a pretrained model."""
    data = _rows(a=40, b=30)
    predictor = forecast.Predictor(2)
    with pytest.raises(ValueError, match="needs preset='high_quality'"):
        predictor.candidates(data, preset=preset, pretrained=True)
    with pytest.raises(ValueError, match="must be True or False"):
        predictor.fit(data, preset="high_quality", pretrained="chronos")
