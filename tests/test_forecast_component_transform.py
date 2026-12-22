# SPDX-License-Identifier: SUL-1.0
"""Frozen transformations on labeled stochastic series and forecast rows."""

import numpy as np
import pandas as pd
import pytest
from sklearn import decomposition, preprocessing

from falak_ml.forecast import component_transform
from falak_ml.forecast import paths, run, seasonal
from falak_ml.forecast.component_transform import fit_component_transform
from falak_ml.forecast.components import Components

_DATES = pd.date_range("2024-01-01", periods=5)
_LABELS = ("west", "east")
_DATA = np.random.default_rng(73).normal(size=(5, 2, 3))


def _history(values=_DATA):
    releases = np.repeat(_DATES.to_numpy()[:, None], 2, axis=1)
    releases[1, 0] = _DATES[4]
    releases[2, 1] = _DATES[4] + pd.Timedelta(1, "D")
    return Components(
        values,
        dates=_DATES,
        components=_LABELS,
        available_at=releases,
        static=pd.DataFrame({"zone": [4, 3]}, index=_LABELS),
    )


def test_selective_fit_tracks_information_times():
    """A late report does not hide the following published observation."""
    history = _history()
    template = preprocessing.StandardScaler(copy=False)
    fitted = fit_component_transform(
        history,
        origin="2024-01-04T19:00:00-05:00",
        transformer=template,
        components=["west"],
    )
    assert fitted.origin == _DATES[4]
    assert fitted.components == ("west",)
    assert not hasattr(template, "mean_")
    assert fitted.summary().to_dict("records") == [
        {"unique_id": "west", "n_samples": 9, "fitted_at": _DATES[3]}
    ]
    result = fitted.transform(history)
    training = _DATA[[0, 2, 3], 0]
    expected = (_DATA[:, 0] - training.mean()) / training.std()
    np.testing.assert_allclose(result.to_array()[:, 0], expected)
    np.testing.assert_array_equal(result.to_array()[:, 1], _DATA[:, 1])
    assert result.available_at.west.tolist() == [
        _DATES[3],
        _DATES[4],
        _DATES[3],
        _DATES[3],
        _DATES[4],
    ]
    pd.testing.assert_series_equal(
        result.available_at.east, history.available_at.east
    )
    pd.testing.assert_frame_equal(result.static, history.static)
    restored = fitted.inverse_transform(result)
    np.testing.assert_allclose(restored.to_array(), _DATA)
    pd.testing.assert_frame_equal(restored.available_at, result.available_at)
    np.testing.assert_array_equal(history.to_array(), _DATA)


def test_joint_whitening():
    """Each eligible draw contributes one vector in the fitted order."""
    history = _history()
    fitted = fit_component_transform(
        history,
        origin=_DATES[4],
        components=["east", "west"],
        joint=True,
        transformer=decomposition.PCA(whiten=True),
    )
    summary = fitted.summary()
    assert summary.n_samples.tolist() == [6, 6]
    assert summary.fitted_at.tolist() == [_DATES[3]] * 2
    transformed = fitted.transform(history)
    rows = transformed.to_array()[[0, 3]].transpose(0, 2, 1).reshape(6, 2)
    np.testing.assert_allclose(rows.mean(axis=0), 0, atol=1e-12)
    np.testing.assert_allclose(np.cov(rows.T), np.eye(2), atol=1e-12)
    latest = history.available_at.max(axis=1).clip(lower=_DATES[3])
    for key in _LABELS:
        assert transformed.available_at[key].tolist() == latest.tolist()

    reversed_data = Components(
        _DATA[:, ::-1], dates=_DATES, components=_LABELS[::-1]
    )
    flipped = fitted.transform(reversed_data)
    np.testing.assert_allclose(
        flipped.to_array()[:, ::-1], transformed.to_array()
    )
    np.testing.assert_allclose(
        fitted.inverse_transform(flipped).to_array(), _DATA[:, ::-1]
    )


@pytest.mark.parametrize("joint", [True, False])
def test_future_perturbation(joint):
    """No unreleased value enters either pooled or per-column parameters."""
    mutated = _DATA.copy()
    mutated[_history().available_at.to_numpy() >= _DATES[4]] += 100_000
    scaled = [
        fit_component_transform(
            _history(values), origin=_DATES[4], joint=joint
        ).transform(_history())
        for values in (_DATA, mutated)
    ]
    np.testing.assert_array_equal(scaled[0].to_array(), scaled[1].to_array())


def test_pooled_histories_and_implicit_releases():
    """Pool unequal histories and draw counts without reordering labels."""
    first = Components(_DATA, dates=_DATES, components=_LABELS)
    second = Components(
        [[5, 10], [3, 9]], dates=_DATES[1:3], components=_LABELS[::-1]
    )
    fitted = fit_component_transform([first, second], origin=_DATES[3])
    assert fitted.summary().n_samples.tolist() == [11, 11]
    fitted_at = _DATES[3] - pd.Timedelta(1, unit="ns")
    assert fitted.summary().fitted_at.tolist() == [fitted_at] * 2
    training = np.vstack(
        [_DATA[:3].transpose(0, 2, 1).reshape(-1, 2), [[10, 5], [9, 3]]]
    )
    data = fitted.transform(second)
    expected = (
        second.to_array()[:, ::-1, 0] - training.mean(0)
    ) / training.std(0)
    np.testing.assert_allclose(data.to_array()[:, ::-1, 0], expected)
    assert (data.available_at == fitted_at).all().all()
    assert first.available_at is None


def test_sample_row_inversion():
    """Forecast rows keep model IDs, draw alignment, references and timing."""
    history = _history()
    fitted = fit_component_transform(
        history,
        origin=_DATES[4],
        joint=True,
        transformer=decomposition.PCA(whiten=True),
    )
    future = Components(
        _DATA[:2], dates=pd.date_range(_DATES[4], periods=2), components=_LABELS
    )

    def frame(source):
        frames = [
            source.to_samples(origin=_DATES[4], model=name)
            for name in ["alpha", "beta"]
        ]
        rows = pd.concat(frames).sample(frac=1.0, random_state=43)
        observed = rows.groupby(["unique_id", "ds"]).prediction.transform(
            "mean"
        )
        return rows.assign(
            actual=observed,
            reference=observed,
            available_at=rows.ds
            + pd.to_timedelta((rows.unique_id == "west").astype(int), unit="D"),
        )

    expected = frame(future)
    expected["available_at"] = expected.ds + pd.Timedelta(1, "D")
    scaled = frame(fitted.transform(future))
    restored = fitted.inverse_samples(scaled)
    pd.testing.assert_frame_equal(restored, expected, check_exact=False)
    assert not scaled.prediction.equals(restored.prediction)

    plain = fitted.transform(future).to_samples(origin=_DATES[4], model="a")
    pd.testing.assert_frame_equal(
        fitted.inverse_samples(plain),
        future.to_samples(origin=_DATES[4], model="a"),
        check_exact=False,
    )
    with pytest.raises(ValueError, match="cutoff"):
        fitted.inverse_samples(plain.assign(origin=_DATES[3]))
    with pytest.raises(ValueError, match="Missing selected"):
        fitted.inverse_samples(plain.query("unique_id == 'east'"))
    with pytest.raises(ValueError):
        fitted.inverse_samples(plain.iloc[1:])


@pytest.mark.parametrize("name", ["robust", "minmax", "boxcox"])
def test_reversible_builtins(name):
    """Implicit non-daily periods also convert to the long panel format."""
    series = Components.from_array(
        [1, 2, 8, 10], dates=pd.date_range(_DATES[0], periods=4, freq="h")
    )
    fitted = fit_component_transform(
        series,
        transformer=name,
        power=0 if name == "boxcox" else None,
        origin=_DATES[0] + pd.Timedelta(3, "h"),
        freq="h",
    )
    transformed = fitted.transform(series)
    if name == "boxcox":
        np.testing.assert_allclose(
            transformed.to_panel(freq="h").frame.y, np.log([1, 2, 8, 10])
        )
    restored = fitted.inverse_transform(transformed)
    np.testing.assert_allclose(restored.to_array(), series.to_array())


@pytest.mark.parametrize("name", ["standard", "robust", "minmax", "boxcox"])
def test_builtins_fit_series_with_the_same_releases_together(name, monkeypatch):
    """One estimator per release pattern gives the scales of separate fits."""
    rng = np.random.default_rng(11)
    dates = pd.date_range("2024-01-01", periods=30)
    delays = np.tile([0, 3, 9], 10)
    releases = dates.to_numpy()[:, None] + delays * np.timedelta64(1, "D")
    releases = releases + np.arange(30) * np.timedelta64(1, "m")
    history = Components(
        rng.gamma(3, 5, size=(30, 30, 2)),
        dates=dates,
        components=[f"s{index}" for index in range(30)],
        available_at=releases,
    )
    build, builds = component_transform.PanelStep.build, []

    def count(step):
        builds.append(step)
        return build(step)

    monkeypatch.setattr(component_transform.PanelStep, "build", count)
    options = {"origin": dates[25], "transformer": name}
    fitted = fit_component_transform(history, **options)
    assert len(builds) == 3
    assert fitted.components == history.components
    alone = [
        fit_component_transform(history, components=[key], **options)
        for key in history.components
    ]
    pd.testing.assert_frame_equal(
        fitted.summary(),
        pd.concat([fit.summary() for fit in alone], ignore_index=True),
    )
    changed = fitted.transform(history)
    restored = fitted.inverse_transform(changed)
    for index, (key, fit) in enumerate(zip(history.components, alone)):
        single = fit.transform(history)
        for result, wanted in (
            (changed, single),
            (restored, fit.inverse_transform(single)),
        ):
            np.testing.assert_allclose(
                result.to_array()[:, index],
                wanted.to_array()[:, index],
                rtol=1e-12,
                atol=1e-12,
            )
            pd.testing.assert_series_equal(
                result.available_at[key], wanted.available_at[key]
            )


def test_custom_estimators_see_one_series_at_a_time():
    """Whitening each series alone must not rotate them into each other."""
    history = Components(_DATA, dates=_DATES, components=_LABELS)
    fitted = fit_component_transform(
        history, origin=_DATES[4], transformer=decomposition.PCA(whiten=True)
    )
    training = _DATA[:4].transpose(0, 2, 1).reshape(-1, 2)
    expected = _DATA - training.mean(axis=0)[None, :, None]
    expected /= training.std(axis=0, ddof=1)[None, :, None]
    changed = fitted.transform(history).to_array()
    np.testing.assert_allclose(np.abs(changed), np.abs(expected))


def test_irregular_and_partial_pool():
    """Explicit releases permit irregular data and unavailable histories."""
    irregular = Components.from_array(
        [1, 2], dates=_DATES[[0, 2]], components=["west"]
    )
    with pytest.raises(ValueError, match="regular dates"):
        fit_component_transform(irregular, origin=_DATES[4])
    future = Components.from_array(
        [1, 2],
        dates=_DATES[[3, 4]],
        available_at=_DATES[[3, 4]],
        components=["west"],
    )
    pooled = [_history(), future]
    with pytest.raises(ValueError, match="label sets"):
        fit_component_transform(pooled, origin=_DATES[2])
    with pytest.raises(ValueError, match="Missing selected"):
        fit_component_transform(pooled, origin=_DATES[2], components=["east"])
    fitted = fit_component_transform(
        pooled, origin=_DATES[2], components=["west"]
    )
    assert fitted.summary().n_samples.tolist() == [3]
    assert fitted.transform(future).shape == future.shape
    with pytest.raises(ValueError, match="Expected Components"):
        fitted.transform("invalid")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"components": []},
        {"components": "west"},
        {"components": ["east", "east"]},
        {"components": ["other"]},
        {"freq": "0D"},
        {"freq": None},
        {"joint": 1},
        {"origin": None},
        {"origin": _DATES[0]},
        {"transformer": decomposition.PCA(n_components=1), "joint": True},
        {
            "transformer": preprocessing.FunctionTransformer(
                func=np.negative, check_inverse=False
            )
        },
        {
            "transformer": preprocessing.FunctionTransformer(
                func=np.log, check_inverse=False
            )
        },
        {
            "transformer": preprocessing.FunctionTransformer(
                inverse_func=np.log, check_inverse=False
            )
        },
    ],
)
def test_reject_invalid_fits(kwargs):
    """Prevents silent shape changes, invalid values and loss of information."""
    with pytest.raises(ValueError):
        fit_component_transform(_history(), **({"origin": _DATES[4]} | kwargs))


@pytest.mark.parametrize("data", [[], "west", [123]])
def test_bad_source(data):
    """Only a Components history or sequence may be pooled."""
    with pytest.raises(ValueError, match="Expected Components"):
        fit_component_transform(data, origin=_DATES[4])


def test_overflow_in_fit_is_rejected():
    """Large finite inputs can still overflow the estimated variance."""
    series = Components([1e300, -1e300], dates=_DATES[:2])
    with pytest.raises(ValueError, match="Invalid numeric transform fit"):
        fit_component_transform(series, origin=_DATES[3])


@pytest.mark.parametrize("joint", [True, False])
def test_restoring_empirical_paths(joint):
    """Affine transforms commute with repetition and error resampling."""
    days = pd.date_range("2025-03-01", periods=36)
    history = Components(
        np.random.default_rng(812).normal(size=(len(days), 2)),
        dates=days,
        components=["north", "south"],
    )
    fit = fit_component_transform(
        history,
        origin=days[14],
        transformer=decomposition.PCA(whiten=True) if joint else "standard",
        joint=joint,
    )

    def simulate(series):
        result = run(
            series.to_frame(),
            {"weekly": seasonal(7)},
            horizon=3,
            windows=5,
            level=None,
            ensemble=False,
            select=False,
        )
        return paths(result, model="weekly", num_samples=20, seed=12)

    expected = simulate(history)
    restored = fit.inverse_samples(simulate(fit.transform(history)))
    pd.testing.assert_frame_equal(restored, expected, check_exact=False)


def test_loss_of_small_values_is_rejected():
    """A tiny-valued series should survive despite larger adjacent series."""
    series = Components(
        [[1e-20, 1.0], [2e-20, 2.0]],
        dates=_DATES[:2],
        components=["one", "two"],
    )
    rounding = preprocessing.FunctionTransformer(
        func=np.round, check_inverse=False
    )
    with pytest.raises(ValueError, match="failed to invert"):
        fit_component_transform(
            series, transformer=rounding, origin=_DATES[3], joint=True
        )
