# SPDX-License-Identifier: SUL-1.0
"""Known inputs chosen by lead in the count models of a predictor."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast

_NAMES = ("poisson", "hurdle", "negative_binomial")
_KEYS = ["unique_id", "ds"]


def _sales(days=70, late=20):
    """Draws counts with an event that is announced one day ahead."""
    rng = np.random.default_rng(5)
    dates = pd.date_range("2025-01-01", periods=days)
    parts = []
    for name in ("east", "west"):
        event = (rng.random(days) < 0.4).astype(float)
        rows = dict(
            unique_id=name,
            ds=dates,
            y=rng.poisson(1 + 4 * event).astype(float),
            event=event,
            known_at=dates - pd.Timedelta(1, "D"),
            cost=rng.choice([0.0, 1.0, 3.0], days),
        )
        parts.append(pd.DataFrame(rows))
    # The second store opens later.
    parts[1] = parts[1].iloc[late:]
    return pd.concat(parts, ignore_index=True)


def _model(name, **options):
    """Uses the last count only, so that each lead has a small design."""
    options = dict(lags=(1,), windows=(), ewm=(), calendar=False) | options
    return forecast.model(name, **options)


def _forecasts(data, name, plan, *, early=False, **options):
    """Returns the forecast and the validation rows of one predictor."""
    if early:
        data = data.assign(known_at="2024-12-01")
    known = [] if plan is None else ["event"]
    predictor = forecast.Predictor(
        3, known=known, known_by_horizon=plan or None, **options
    ).fit(data, {"counts": _model(name)}, windows=2)
    future = None
    if known:
        future = predictor.make_future_dataframe()
        future["event"] = future["ds"].eq(predictor.origin).astype(float)
        future["known_at"] = "2025-01-01" if early else data["ds"].max()
    result = predictor.predict(future, model="counts")
    rows = [result, predictor.validation_predictions()]
    return [
        part.set_index(["horizon", "origin", "unique_id"])["prediction"]
        for part in rows
    ]


@pytest.mark.parametrize("sample_weight", (None, "cost"))
@pytest.mark.parametrize("delay", (0, 2))
@pytest.mark.parametrize("name", _NAMES)
def test_each_lead_uses_its_own_inputs(name, delay, sample_weight):
    """Lead 1 matches a model with the event, later leads one without it."""
    data = _sales()
    # Validation bridges the days whose counts were reported late.
    late = (data["ds"] >= "2025-02-25") * delay * pd.Timedelta(1, "D")
    data["available_at"] = (data["ds"] + late).clip(upper=data["ds"].max())
    options = dict(sample_weight=sample_weight)
    actual = _forecasts(data, name, {2: [], 3: []}, **options)
    absent = _forecasts(data, name, None, **options)
    everywhere = _forecasts(data, name, {}, early=True, **options)
    for found, with_event, without in zip(
        actual, everywhere, absent, strict=True
    ):
        pd.testing.assert_series_equal(found.loc[[1]], with_event.loc[[1]])
        pd.testing.assert_series_equal(found.loc[[2, 3]], without.loc[[2, 3]])
        assert not np.allclose(found.loc[1], without.loc[1])


def _planned(predictor, events=(1.0, 1.0, 1.0)):
    """Fills the event column of the next three days."""
    rows = predictor.make_future_dataframe()
    last = predictor.origin - pd.Timedelta(1, "D")
    return rows.assign(event=list(events) * 2, known_at=last)


@pytest.mark.parametrize("strategy", ("direct", "stacked"))
def test_unused_days_need_no_values(strategy, tmp_path):
    """Only the first two days react to the event, also after a reload."""
    data = _sales()
    split = data["ds"] < "2025-03-01"
    options = dict(known=["event"], known_by_horizon={3: []})
    data["known_at"] -= pd.Timedelta(1, "D")
    predictor = forecast.Predictor(3, **options)
    models = {"counts": _model("poisson", strategy=strategy)}
    predictor.fit(data[split], models, windows=2)
    base = predictor.predict(_planned(predictor), model="counts")
    future = _planned(predictor, (1.0, 0.0, np.nan))
    future.loc[future["event"].isna(), "known_at"] = pd.NaT
    moved = predictor.predict(future, model="counts")
    change = base["prediction"].ne(moved["prediction"])
    assert change.tolist() == [False, True, False] * 2

    predictor.save(tmp_path / "counts", data_only=True)
    restored = forecast.Predictor.load(tmp_path / "counts")
    pd.testing.assert_frame_equal(
        restored.predict(future, model="counts"), moved
    )
    restored.update(data[~split], refit=True)
    fresh = forecast.Predictor(3, **options).fit_single(data, models["counts"])
    np.testing.assert_allclose(
        restored.predict(_planned(fresh), model="counts")["prediction"],
        fresh.predict(_planned(fresh))["prediction"],
    )
    with pytest.raises(ValueError, match="event is empty for east on"):
        restored.predict(_planned(fresh, (1.0, np.nan, np.nan)))


def test_one_fit_for_all_leads_is_refused():
    """A recursive count model has no separate inputs for each lead."""
    predictor = forecast.Predictor(3, known=["event"], known_by_horizon={3: []})
    recipe = _model("poisson", strategy="recursive")
    with pytest.raises(ValueError, match="known_by_horizon. Remove 'rate'"):
        predictor.fit(_sales(), {"rate": recipe}, windows=2)
    for name in _NAMES:
        assert forecast.model_capabilities(name).known_by_horizon
    recursive = forecast.model_capabilities("poisson", strategy="recursive")
    assert not recursive.known_by_horizon
