# SPDX-License-Identifier: SUL-1.0
"""Checks spend_effect on known returns and against an exact calculation."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import effects
from falak_ml.effects import _spend_design
from falak_ml.effects import _spend_sampler

# Middles and widths of the steps, which are finer close to zero.
_ENDS = 4 * np.linspace(0, 1, 301) ** 2
_SIZES, _WIDTHS = (_ENDS[1:] + _ENDS[:-1]) / 2, np.diff(_ENDS)


def _problem():
    """Provides 40 periods with two channels that have three shapes."""
    rng = np.random.default_rng(0)
    first = rng.gamma(2, 1, 40)
    spend = first, first + rng.gamma(2, 1, 40)
    options = _spend_design.Shapes(
        decay=np.array([0.0, 0.5, 0.8]),
        half=np.array([1.0, 2, 0.5]),
        bend=np.array([1.0, 0.5, 0.75]),
        weight=np.log([0.5, 1, 2]),
    )
    columns = np.hstack(
        [_spend_design.responses(channel, options) for channel in spend]
    )
    columns = columns / columns.mean(axis=0)
    sales = columns[:, [1, 5]] @ [0.8, 0.5] + rng.normal(0, 0.5, 40)
    base = _spend_design.Baseline(
        np.column_stack([np.ones(40), np.linspace(-1, 1, 40)]),
        np.array([100.0, 4.0]),
    )
    return columns, sales - sales.mean(), base, options


def _misfits(columns, sales, inverse) -> np.ndarray:
    """Returns squared errors by shape and size of both channels."""
    pairs, pulls = columns.T @ inverse @ columns, columns.T @ inverse @ sales
    own = np.diag(pairs)[:, None] * _SIZES**2 - 2 * pulls[:, None] * _SIZES
    both = np.einsum("st,a,b->satb", pairs[:3, 3:], _SIZES, _SIZES)
    return (
        sales @ inverse @ sales
        + own[:3, :, None, None]
        + own[None, None, 3:]
        + 2 * both
    )


def _exact(columns, sales, base, options, spread: float) -> np.ndarray:
    """Returns the chance of all shapes and sizes from full covariances."""
    scales = spread * _spend_sampler.SCALES
    prior = np.exp(-0.5 * (_SIZES[:, None] / scales) ** 2) / scales
    prior = options.weight[:, None] + np.log(prior.sum(axis=1) * _WIDTHS)
    apart = np.abs(np.subtract.outer(np.arange(40), np.arange(40)))
    total = -np.inf
    for echo in _spend_sampler.ECHOES:
        spreads = echo**apart / (1 - echo**2)
        spreads = spreads + base.values * base.freedom @ base.values.T
        misfits = _misfits(columns, sales, np.linalg.inv(spreads))
        volume = -0.5 * np.linalg.slogdet(spreads)[1]
        total = np.logaddexp(total, volume - 20 * np.log(misfits))
    total = total + prior[:, :, None, None] + prior
    return np.exp(total - total.max()) / np.exp(total - total.max()).sum()


def test_draws_follow_the_exact_chances(monkeypatch) -> None:
    """Averages, ends and shapes agree with integration on a fine grid."""
    monkeypatch.setattr(_spend_sampler, "_STEPS", (200, 1500))
    columns, sales, base, options = _problem()
    beliefs = _spend_sampler.Beliefs(
        np.zeros(2), np.full(2, 1.5), np.zeros(2, dtype=bool)
    )
    draws = _spend_sampler.draw(columns, sales, base, options, beliefs)
    exact = _exact(columns, sales, base, options, 1.5)
    for channel, chances in enumerate(
        (exact.sum(axis=(2, 3)), exact.sum(axis=(0, 1)))
    ):
        shapes, found = draws.shape[:, channel], draws.size[:, channel]
        shares = np.bincount(shapes, minlength=3) / len(shapes)
        assert shares == pytest.approx(chances.sum(axis=1), abs=0.015)
        sizes = chances.sum(axis=0)
        assert found.mean() == pytest.approx(sizes @ _SIZES, abs=0.015)
        ends = np.interp([0.05, 0.5, 0.95], np.cumsum(sizes), _ENDS[1:])
        found = np.quantile(found, [0.05, 0.5, 0.95])
        assert found == pytest.approx(ends, abs=0.03)


def test_channel_that_never_levels_off() -> None:
    """The range holds a return that is the same at every spend."""
    data, _ = _spend(100)
    rng = np.random.default_rng(3)
    data["sales"] = 500 + 2 * data["web"] + rng.normal(0, 5, 100)
    found = effects.spend_effect(data, ["web"], "sales", models=["curves"])
    row = found.channels().iloc[0]
    assert row["return_low"] < 2.01 and row["return_high"] < 2.4
    assert row["return"] == pytest.approx(2, abs=0.2)


def test_mixed_columns_rebuild_every_shape() -> None:
    """The short form of the shapes loses next to nothing."""
    spend = np.random.default_rng(1).gamma(2, 1, 104)
    columns = _spend_design.responses(spend, _spend_design.shapes(7))
    mixed, recipe = _spend_sampler.basis(columns)
    assert mixed.shape[1] < columns.shape[1] / 5
    np.testing.assert_allclose(mixed @ recipe, columns, atol=1e-3)


def _spend(count: int = 156, seed: int = 0) -> tuple[pd.DataFrame, float]:
    """Adds a delayed, leveling effect of tv to seasonal weekly sales."""
    rng = np.random.default_rng(seed)
    tv = rng.gamma(4, 25, count) * (rng.uniform(size=count) < 0.5)
    web = rng.gamma(4, 10, count)
    late = _spend_design.carried(tv, 0.5)
    added = 400 * late / (late + 100)
    year = 100 * np.sin(np.arange(count) * 2 * np.pi / 52)
    data = pd.DataFrame(
        {
            "ds": pd.date_range("2021-01-04", periods=count, freq="7D"),
            "tv": tv,
            "web": web,
            "sales": 1000 + year + added + rng.normal(0, 15, count),
        }
    )
    return data, added.sum()


def test_carried_spend_matches_a_loop() -> None:
    """The delayed spend keeps a share of the previous period."""
    spend = np.array([4.0, 0, 0, 8, 0, 0, 0, 0, 2])
    late, expected = spend[:8].mean(), []
    for value in spend:
        late = 0.3 * late + 0.7 * value
        expected.append(late)
    assert _spend_design.carried(spend, 0.3) == pytest.approx(expected)


def test_spend_finds_the_channel_that_works() -> None:
    """The range holds the true sales of tv, and web stays near zero."""
    data, truth = _spend()
    found = effects.spend_effect(data, ["tv", "web"], "sales")
    table = found.channels().set_index("channel")
    assert table.loc["tv", "return_low"] < truth / data["tv"].sum()
    assert truth / data["tv"].sum() < table.loc["tv", "return_high"]
    assert table.loc["web", "return_low"] < 0.2
    dates = found.by_date()
    np.testing.assert_allclose(
        dates[["tv", "web", "without_spend"]].sum(axis=1), data["sales"]
    )
    split = found.split().set_index("channel")
    assert split.loc["tv", "suggested"] > split.loc["tv", "now"]
    assert split.loc["total", "suggested"] == pytest.approx(
        split.loc["total", "now"]
    )
    curve = found.curve("tv")
    assert curve["sales"].iat[0] == 0
    assert (curve["sales"].diff().dropna() > 0).all()
    assert (curve["sales"].diff().diff().dropna() < 1e-9).all()


def test_spend_that_works_best_at_first() -> None:
    """The range holds the return of a curve that rises like a square root."""
    held = []
    for seed in range(3):
        rng = np.random.default_rng(seed)
        tv, web = rng.gamma(3, 100, 150), rng.gamma(2, 80, 150)
        added = np.column_stack([52 * tv**0.5, 55 * web**0.5])
        noise = rng.normal(0, 150, 150)
        dates = pd.date_range("2023-01-02", periods=150, freq="7D")
        data = pd.DataFrame({"ds": dates, "tv": tv, "web": web})
        data["sales"] = 3000 + added.sum(axis=1) + noise
        table = effects.spend_effect(
            data, ["tv", "web"], "sales", models=["curves"]
        ).channels()
        truth = added.sum(axis=0) / [tv.sum(), web.sum()]
        held += list(table["return_low"] < truth)
        held += list(truth < table["return_high"])
    assert np.mean(held) > 0.9


def test_spend_takes_a_known_return_seriously() -> None:
    """An experiment moves and narrows the return of its channel."""
    data, _ = _spend(60)
    options = dict(models=["curves"])
    free = effects.spend_effect(data, ["tv", "web"], "sales", **options)
    known = effects.spend_effect(
        data, ["tv", "web"], "sales", known={"web": (1.0, 1.2)}, **options
    )
    first = free.channels().set_index("channel").loc["web"]
    second = known.channels().set_index("channel").loc["web"]
    assert abs(second["return"] - 1.1) < abs(first["return"] - 1.1)


def test_spend_messages() -> None:
    """Wrong input stops with the next step."""
    data, _ = _spend(60)
    with pytest.raises(ValueError, match="At least 40"):
        effects.spend_effect(data.head(20), ["tv"], "sales")
    with pytest.raises(ValueError, match="Some periods are missing"):
        effects.spend_effect(data.drop(index=10), ["tv"], "sales")
    with pytest.raises(ValueError, match="has gaps"):
        effects.spend_effect(data.replace(0, np.nan), ["tv"], "sales")
    with pytest.raises(ValueError, match="isn't in spend"):
        effects.spend_effect(data, ["tv"], "sales", known={"radio": (1, 2)})
