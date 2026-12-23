# SPDX-License-Identifier: SUL-1.0
"""Tests that a preferred model stays unless a rival wins clearly."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from falak_ml import forecast
from falak_ml.forecast import _choice
from falak_ml.forecast import _objective
from falak_ml.forecast import _predictor_fit
from falak_ml.forecast import _predictor_stages
from falak_ml.forecast import _preferred
from falak_ml.forecast import _pretrained_presets

_LEVELS = (0.1, 0.5, 0.9)


def _rows(days=60):
    """Returns two flat series, so a constant forecast has a known error."""
    dates = pd.date_range("2025-01-01", periods=days)
    return pd.concat(
        [
            pd.DataFrame({"unique_id": name, "ds": dates, "y": 10.0})
            for name in "ab"
        ],
        ignore_index=True,
    )


def _constant(value, noise=0.0):
    """Misses by a fixed amount, plus an amount that depends on the date."""

    def predict(history, future, *, freq):
        assert freq == "D"
        origin = history["ds"].max().day_of_year
        return future.assign(prediction=value + noise * (origin % 4 == 0))

    return predict


def _spread(value, noise=0.0):
    """Repeats a point model at every quantile level."""
    point = _constant(value, noise)

    def predict(history, future, *, freq):
        rows = point(history, future, freq=freq)
        rows = rows.loc[rows.index.repeat(len(_LEVELS))]
        return rows.assign(quantile=np.tile(_LEVELS, len(future)))

    return predict


@pytest.mark.parametrize(
    "rival, windows, kept",
    [
        # Better on every date.
        (_constant(10.5), 3, False),
        # Two dates are too few, however large the gain.
        (_constant(10.5), 2, True),
        # Better on average only because of one date out of four.
        (_constant(12.1, noise=-1.0), 4, True),
    ],
)
def test_point_choice(rival, windows, kept):
    """The blend needs a steady gain over at least three dates."""
    models = {"steady": _constant(12.0), "rival": rival}
    options = dict(windows=windows, step=1, ensemble_size=1)
    predictor = forecast.Predictor(1)
    free = predictor.fit(_rows(), models, **options).predict()
    assert free["prediction"].ne(12.0).any()
    held = predictor.fit(_rows(), models, prefer="steady", **options)
    assert held.predict()["prediction"].eq(12.0).all() == kept
    assert held.choice.dates == windows
    assert str(held.choice).startswith("Kept" if kept else "Replaced")
    assert set(held.leaderboard()["model"]) == {"steady", "rival", "ensemble"}


def test_blend_replaces_the_preferred_model():
    """Two rivals that miss on opposite sides beat it only when averaged."""
    models = {
        "steady": _constant(13.0),
        "low": _constant(8.0),
        "high": _constant(12.0),
    }
    predictor = forecast.Predictor(1).fit(
        _rows(), models, prefer="steady", windows=3, step=1
    )
    assert predictor.weights["low"] > 0 and predictor.weights["high"] > 0
    assert predictor.predict()["prediction"].sub(10.0).abs().lt(0.5).all()
    assert predictor.choice.gain > 0.9 and predictor.choice.confidence == 1


def test_confidence_matches_a_paired_t_test():
    """Four dates with gains of one, two, three and four errors."""
    losses = pd.DataFrame({"old": 10.0, "new": [9.0, 8.0, 7.0, 6.0]})
    wins, choice = _choice.duel(losses, "new")
    expected = stats.ttest_rel(losses.old, losses.new, alternative="greater")
    assert choice.confidence == pytest.approx(1 - expected.pvalue)
    assert wins and choice.gain == pytest.approx(0.25)
    assert "error was 25.0% lower" in str(choice)
    losses = pd.DataFrame({"old": 1.0, "new": [2.0, 0.0, 1.1]})
    wins, choice = _choice.duel(losses, "new")
    assert not wins and "3.3% higher" in str(choice)


def _equal_models(seed):
    """Returns 13 equally good models that never cancel each other out."""
    names = ["steady", *(f"m{index}" for index in range(12))]
    dates = pd.date_range("2025-01-01", periods=5)
    rows = pd.DataFrame(
        [(name, date) for name in names for date in dates],
        columns=["model", "origin"],
    )
    rows = rows.assign(unique_id="a", ds=rows["origin"], horizon=1)
    rows = rows.assign(reference=0.0, actual=0.0, available_at=rows["origin"])
    errors = np.random.default_rng(seed).uniform(0.5, 1.5, len(rows))
    return rows.assign(prediction=errors)


def test_luck_rarely_replaces_the_preferred_model():
    """Scores a blend only on dates that did not shape it."""
    fit = _preferred.Blending(
        _predictor_stages.select,
        _predictor_fit.combine,
        _objective.PredictorObjective(),
        10,
    )
    gains, switches = [], 0
    for seed in range(20):
        rows = _equal_models(seed)
        kept, choice = _preferred.votes(rows, fit.votes(rows), "steady", fit)
        gains.append(choice.gain or 0.0)
        switches += kept != {"steady": 1}
    assert switches <= 4
    assert abs(np.mean(gains)) < 0.1


@pytest.mark.parametrize("windows, kept", [(2, True), (3, False)])
def test_portfolio_keeps_the_published_model(
    monkeypatch, tmp_path, windows, kept
):
    """Naive has no error here, but two dates are too few to say so."""
    monkeypatch.setattr(
        _pretrained_presets, "model", lambda *_, **__: _constant(12.0)
    )
    result = forecast.tune_portfolio(
        _rows(),
        forecast.Predictor(1),
        preset="pretrained_fast",
        ensemble_windows=windows,
        validation_refit=True,
    )
    tuned = result.predictor
    assert result.family_order == ("naive", "seasonal", "chronos")
    assert tuned.predict()["prediction"].eq(12.0).all() == kept
    assert tuned.choice.preferred == "chronos" and tuned.choice.dates == windows
    path = tmp_path / "portfolio.falak"
    result.save(path)
    again = forecast.PortfolioResult.load(path, trusted=True).predictor
    assert again.choice == tuned.choice and again.weights == tuned.weights


def test_your_own_weights(tmp_path):
    """Fixed weights survive an archive, and past dates only score them."""
    models = {
        "low": forecast.four_theta(),
        "high": forecast.seasonal(7),
        "off": forecast.seasonal(1),
    }
    data = _rows()
    data["y"] += np.arange(len(data)) % 7
    weights = {"low": 0.6, "high": 0.3, "off": 0}
    predictor = forecast.Predictor(1).fit(data, models, weights=weights)
    assert predictor.weights == pytest.approx(
        {"low": 2 / 3, "high": 1 / 3, "off": 0}
    )
    assert str(predictor.choice) == (
        "You chose a blend of low (67%) and high (33%)."
    )
    parts = [
        predictor.predict(model=name).prediction for name in ("low", "high")
    ]
    np.testing.assert_allclose(
        predictor.predict().prediction, (2 * parts[0] + parts[1]) / 3
    )
    predictor.save(tmp_path / "model", data_only=True)
    restored = forecast.Predictor.load(tmp_path / "model")
    assert restored.choice == predictor.choice
    assert restored.weights == predictor.weights


@pytest.mark.parametrize(
    "options, message",
    [
        (dict(weights={"other": 1}), "Unknown candidates"),
        (dict(weights={"steady": -1}), "nonnegative"),
        (dict(weights={"steady": float("nan")}), "nonnegative"),
        (dict(weights={"steady": 0}), "positive"),
        (dict(weights=[1]), "must map"),
        (dict(weights={"steady": 1}, prefer="steady"), "replace prefer"),
        (dict(weights={"steady": 1}, windows=(2, 1)), "replace prefer"),
    ],
)
def test_bad_weights(options, message):
    with pytest.raises(ValueError, match=message):
        forecast.Predictor(1).fit(
            _rows(), {"steady": _constant(12.0)}, **options
        )


def _refreshed(rename=False, **options):
    """Fits 40 days, then learns new weights on the last 20."""
    data = _rows()
    old = data["ds"] < "2025-02-10"
    models = {"steady": _constant(12.0), "rival": _constant(12.1, noise=-1.0)}
    base = forecast.Predictor(1).fit(
        data[old], models, prefer="steady", windows=4, step=1, **options
    )
    if rename:
        base = forecast.refit_predictor(base, models="steady")
    return base, forecast.refresh_predictor(base, data[~old], windows=4)


def test_refresh_keeps_the_preferred_model():
    """One lucky date out of four is not enough on the new dates either."""
    base, renewed = _refreshed()
    assert base.weights == renewed.weights == {"steady": 1, "rival": 0}
    assert renewed.choice.preferred == "steady"
    assert renewed.choice.dates == 4
    assert str(renewed.choice).startswith("Kept steady. On 4 past dates")


def test_refresh_follows_a_renamed_model():
    """A refit gives the preferred model a new name."""
    base, renewed = _refreshed(rename=True)
    assert base.choice.preferred == "steady_FULL"
    assert renewed.weights == {"steady_FULL": 1, "rival": 0}
    assert str(renewed.choice).startswith("Kept steady_FULL.")


def test_refresh_after_the_preferred_model_left():
    """A blend that replaced it can drop it, which ends the preference."""
    data = _rows()
    old = data["ds"] < "2025-02-10"
    models = {"steady": _constant(12.0), "rival": _constant(10.5)}
    base = forecast.Predictor(1).fit(
        data[old], models, prefer="steady", windows=3, keep="blend"
    )
    assert base.choice.preferred == "steady"
    assert base.model_names == ("rival", "ensemble")
    renewed = forecast.refresh_predictor(base, data[~old])
    assert renewed.weights == {"rival": 1}
    assert renewed.choice.preferred is None


def test_live_updates_keep_the_preferred_model(tmp_path):
    """One good live forecast is not enough. Three steady ones are."""
    data = _rows(20)
    models = {"steady": forecast.seasonal(1), "rival": forecast.seasonal(2)}
    odd = data["ds"].dt.day % 2
    data["y"] = 10.0 + odd
    start = data["ds"] < "2025-01-11"
    flat = data.assign(y=data["y"].where(~start, 10.0))
    base = forecast.Predictor(1).fit(
        flat[start], models, prefer="steady", windows=3
    )
    assert base.weights["steady"] == 1
    live = forecast.LivePredictor(base, ensemble_size=1)
    for day in sorted(flat.loc[~start, "ds"].unique())[:6]:
        live.predict()
        live.update(flat[flat["ds"] == day])
    updates = live.updates[live.updates["model"] == "rival"]
    assert updates["weight"].iloc[1] == 0 and updates["weight"].iloc[-1] == 1
    assert (
        updates["reason"].iloc[1].startswith("Kept steady. Replacing it takes")
    )
    assert updates["reason"].iloc[-1].startswith("Replaced steady with rival")
    live.save(tmp_path / "live", data_only=True)
    restored = forecast.LivePredictor.load(tmp_path / "live")
    pd.testing.assert_frame_equal(restored.updates, live.updates)


@pytest.mark.parametrize("rank_by", ["quantile", "point"])
@pytest.mark.parametrize("windows, winner", [(3, "rival"), (2, "steady")])
def test_quantile_choice(tmp_path, rank_by, windows, winner):
    """The rule survives an archive, a refresh and a new window."""
    data = _rows()
    models = {"steady": _spread(12.0), "rival": _spread(10.5)}
    result = forecast.Predictor(1).fit_quantiles(
        data,
        models,
        windows=windows,
        step=1,
        ensemble=False,
        prefer="steady",
        rank_by=rank_by,
    )
    assert result.selected_model == winner
    assert result.leaderboard["model"].iat[0] == "rival"
    assert result.choice.preferred == "steady"
    result.save(tmp_path / "models.pkl")
    restored = forecast.AutoQuantiles.load(
        tmp_path / "models.pkl", trusted=True
    )
    assert restored.selected_model == winner
    assert result.refresh(data).selected_model == winner
    assert result.advance(_rows(61)).selected_model == winner


def test_missing_preference():
    """Compacting may drop the preferred model. Unknown names fail early."""
    models = {"steady": _spread(12.0), "rival": _spread(10.5)}
    options = dict(horizon=1, windows=2, ensemble=False)
    result = forecast.auto_quantiles(
        _rows(), models, prefer="steady", **options
    )
    small = result.compact("rival")
    assert small.selected_model == "rival"
    assert small.refresh(_rows()).selected_model == "rival"
    with pytest.raises(ValueError, match="Unknown candidate in prefer"):
        forecast.auto_quantiles(_rows(), models, prefer="other", **options)
    points = {"steady": _constant(12.0)}
    with pytest.raises(ValueError, match="Unknown candidate in prefer"):
        forecast.Predictor(1).fit(_rows(), points, prefer="other")
    with pytest.raises(ValueError, match="staged windows"):
        forecast.Predictor(1).fit(
            _rows(), points, prefer="steady", windows=(2, 1)
        )
