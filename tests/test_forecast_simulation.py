# SPDX-License-Identifier: SUL-1.0
"""Checks simulation laws, calendar alignment, and separated outcomes."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast.simulation import SimulatedPanel, simulate_panel


def test_backtest_then_score_unseen_dates():
    """A runner can see the schedule, while the test labels stay separate."""
    case = simulate_panel()
    assert isinstance(case, SimulatedPanel)
    assert case.frame.shape == (3 * (112 + 7), 6)
    assert case.truth.shape == (3 * 7, 6)
    assert case.known == ("promotion",)
    assert set(case.frame.promotion) == {0, 1}
    assert case.frame.known_at.eq(case.frame.ds.min()).all()
    assert case.frame.y.isna().equals(case.frame.available_at.isna())
    assert not {"actual", "conditional_mean", "conditional_std"}.intersection(
        case.frame.columns
    )
    result = forecast.run(
        case.frame,
        {"ridge": forecast.regression()},
        known=case.known,
        freq=case.freq,
        horizon=case.horizon,
        windows=3,
        select=False,
        ensemble=False,
        level=None,
    )
    assert result.backtest.ds.max() < case.truth.ds.min()
    scored = result.future.merge(
        case.truth, on=["unique_id", "ds"], validate="one_to_one"
    )
    assert scored.shape[0] == 21
    assert (scored.available_at >= scored.ds).all()
    assert np.isfinite(scored.prediction).all()
    report = forecast.evaluate(scored)
    assert report.loc[0, "n"] == 21
    assert report.loc[0, "mae"] == pytest.approx(
        (scored.prediction - scored.actual).abs().mean()
    )


def test_zero_noise_and_known_schedule():
    """Verify phase offset, slope and covariates using a four-step cosine."""
    case = simulate_panel(
        4,
        series=2,
        horizon=4,
        level=3,
        slope=1,
        period=4,
        amplitude=2,
        promotion=-5,
        sigma=0,
    )
    assert case.frame.promotion.sum() > 0
    for i, (_, group) in enumerate(case.frame.groupby("unique_id")):
        truth = case.truth[case.truth.unique_id == group.unique_id.iloc[0]]
        season = np.roll([2, 0, -2, 0], -i)
        expected = 3 + np.arange(8) + np.tile(season, 2)
        expected = expected - 5 * group.promotion.to_numpy()
        np.testing.assert_allclose(group.y.head(4), expected[:4], atol=1e-14)
        np.testing.assert_allclose(truth.actual, expected[4:])
        np.testing.assert_array_equal(truth.conditional_mean, truth.actual)
        assert (truth.conditional_std == 0).all()


def test_monthly_history_through_a_leap_day():
    """Month starts and end-of-period releases use UTC after conversion."""
    case = simulate_panel(
        2,
        series=1,
        horizon=2,
        start=pd.Timestamp("2023-12-31 19:00-05:00"),
        freq="MS",
        promotion=0,
    )
    assert not case.known
    assert "promotion" not in case.frame and "known_at" not in case.frame
    panel = forecast.prepare(case.frame, freq=case.freq, known=case.known)
    assert panel.next_date == pd.Timestamp("2024-03-01")
    tick = pd.Timedelta(1, "ns")
    assert panel.frame.available_at.iloc[-1] == panel.next_date - tick
    assert case.truth.available_at.iloc[-1] == pd.Timestamp("2024-05-01") - tick
    history, future = panel.window(panel.next_date, case.horizon)
    assert len(history) == 2
    pd.testing.assert_frame_equal(future, case.truth[["unique_id", "ds"]])


def test_conditional_moments_with_negative_persistence():
    """An innovation at step h contributes sigma^2 to forecast variance."""
    case = simulate_panel(
        8,
        series=1,
        horizon=3,
        promotion=0,
        level=0,
        slope=0,
        amplitude=0,
        phi=-0.5,
        sigma=2,
    )
    final = case.frame.y.dropna().iloc[-1]
    assert final != 0
    np.testing.assert_allclose(
        case.truth.conditional_mean, final * np.array([-0.5, 0.25, -0.125])
    )
    np.testing.assert_allclose(case.truth.conditional_std**2, [4, 5, 5.25])


@pytest.mark.parametrize("shared", [0, 0.36, 1])
def test_innovation_variance_and_cross_series_correlation(shared):
    """Recover the innovations without using the generator's random state."""
    case = simulate_panel(
        5000,
        series=2,
        horizon=1,
        promotion=0,
        level=0,
        slope=0,
        amplitude=0,
        shared=shared,
        sigma=3,
        phi=0.7,
    )
    y = (
        case.frame.dropna()
        .pivot(index="ds", columns="unique_id", values="y")
        .to_numpy()
    )
    innovations = y[1:] - 0.7 * y[:-1]
    np.testing.assert_allclose(innovations.std(axis=0), 3, atol=0.12)
    assert np.corrcoef(innovations.T)[0, 1] == pytest.approx(shared, abs=0.04)
    if shared == 1:
        np.testing.assert_array_equal(y[:, 0], y[:, 1])


def test_extensions_preserve_existing_rows_and_random_streams():
    """Larger test sets and additional series keep the first paths intact."""
    base = simulate_panel(25, series=2, horizon=4, seed=np.int64(19))
    expanded = simulate_panel(25, series=3, horizon=8, seed=19)
    for original, larger in [
        (base.frame, expanded.frame),
        (base.truth, expanded.truth),
    ]:
        subset = larger[
            larger.unique_id.isin(original.unique_id)
            & (larger.ds <= original.ds.max())
        ]
        pd.testing.assert_frame_equal(original, subset.reset_index(drop=True))
    extended = simulate_panel(29, series=2, horizon=1, seed=19)
    revealed = extended.frame[extended.frame.ds.isin(base.truth.ds)]
    np.testing.assert_array_equal(revealed.y, base.truth.actual)
    np.testing.assert_array_equal(
        revealed.available_at, base.truth.available_at
    )
    assert not base.truth.equals(simulate_panel(25, series=2, horizon=4).truth)


def test_one_step_with_nearly_persistent_noise():
    """Even a single observation yields a valid prediction distribution."""
    phi = np.nextafter(1, 0)
    case = simulate_panel(
        1,
        series=1,
        horizon=1,
        phi=phi,
        amplitude=0,
        slope=0,
        level=0,
        promotion=0,
        sigma=4,
        freq="h",
    )
    assert case.truth.conditional_std.item() == 4
    assert case.truth.conditional_mean.item() == case.frame.y.iloc[0] * phi


@pytest.mark.parametrize(
    ("keyword", "invalid"),
    [
        ("series", 0),
        ("length", -1),
        ("horizon", True),
        ("period", 1.5),
        ("period", 2**70),
        ("seed", -2),
        ("seed", True),
        ("seed", 1.5),
        ("seed", np.timedelta64(2, "D")),
        ("level", np.inf),
        ("level", 10**500),
        ("slope", False),
        ("amplitude", np.nan),
        ("promotion", "20"),
        ("phi", -1),
        ("phi", 1),
        ("sigma", -0.5),
        ("shared", 1.01),
        ("shared", -0.01),
        ("start", "not-a-date"),
        ("start", pd.NaT),
        ("start", 10**500),
        ("freq", "0D"),
        ("freq", "ME"),
    ],
)
def test_rejects_invalid_simulation_options(keyword, invalid):
    with pytest.raises(ValueError, match=keyword):
        simulate_panel(**{keyword: invalid})


def test_invalid_scale_does_not_return_partial_series():
    with pytest.raises(ValueError, match="floating point"):
        simulate_panel(slope=1e308)
