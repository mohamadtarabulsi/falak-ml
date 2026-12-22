# SPDX-License-Identifier: SUL-1.0
"""Ranges that follow the outcomes of a live forecast."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import _live_ranges
from falak_ml.forecast import _scaled_errors as scaled
from falak_ml.forecast.live_predictor import LivePredictor

_START = 60


def _panel(scale=1.0, days=80):
    """Returns noise whose size changes to scale on day 63."""
    noise = np.random.default_rng(3).normal(size=(4, days))
    noise[:, 63:] *= scale
    dates = pd.date_range("2025-01-01", periods=days)
    return pd.concat(
        [
            pd.DataFrame({"unique_id": name, "ds": dates, "y": 50 + values})
            for name, values in zip("abcd", noise)
        ],
        ignore_index=True,
    )


def _run(data, days=18, **options):
    dates = data["ds"].drop_duplicates().tolist()
    models = {"week": forecast.seasonal(7)}
    fitted = forecast.Predictor(2).fit(
        data[data["ds"] < dates[_START]], models, windows=8
    )
    live = LivePredictor(fitted, **options)
    for day in dates[_START : _START + days]:
        live.predict()
        live.update(data[data["ds"] == day])
    live.predict()
    return live


@pytest.fixture(name="jump", scope="module")
def _jump():
    return _run(_panel(scale=5.0))


def _widths(rows):
    return (rows["upper"] - rows["lower"]).groupby(rows["origin"]).median()


def test_width_follows_a_jump(jump):
    widths = _widths(jump.ranges())
    assert widths.iloc[-1] > 2 * widths.iloc[2]
    assert "times as wide as at the start" in jump.range_report()
    calm = _run(_panel(scale=0.2))
    widths = _widths(calm.ranges())
    assert widths.iloc[-1] < 0.7 * widths.iloc[2]
    assert "narrower than at the start" in calm.range_report()


def test_later_outcomes_never_change_an_issued_range(jump):
    """The range at an origin is the one shown on that day."""
    data = _panel(scale=5.0)
    final = jump.ranges().set_index(["origin", "unique_id", "horizon"])
    for days in (0, 6):
        early = _run(data, days=days)
        rows = early.ranges().set_index(["origin", "unique_id", "horizon"])
        for side in ("lower", "upper"):
            pd.testing.assert_series_equal(
                rows[side], final.loc[rows.index, side]
            )


def test_saved_ranges_come_back(jump, tmp_path):
    path = tmp_path / "live.falak"
    jump.save(path)
    again = LivePredictor.load(path)
    pd.testing.assert_frame_equal(again.ranges(0.8), jump.ranges(0.8))
    assert again.range_report() == jump.range_report()


def test_levels_nest_and_leave_forecasts_alone(jump):
    wide, narrow = jump.ranges(0.95), jump.ranges(0.5)
    assert (wide["lower"] <= narrow["lower"]).all()
    assert (wide["upper"] >= narrow["upper"]).all()
    blend = jump.forecasts.query("model == 'ensemble'").reset_index(drop=True)
    pd.testing.assert_series_equal(wide["prediction"], blend["prediction"])
    pending = wide["actual"].isna()
    assert wide["inside"].isna().equals(pending) and pending.any()


def test_one_miss_and_one_hit_move_the_width_by_the_step():
    """With equal errors only the correction is left."""
    dates = pd.date_range("2025-01-01", periods=6)
    values = np.ones((1, 6, 1))
    values[0, ::2] = -1.0
    published = dates.to_numpy()[None, :, None] + np.timedelta64(12, "h")
    errors = _live_ranges.Errors(pd.Index(["a"]), dates, values, published, 4)
    _, upper = _live_ranges.offsets(errors, np.array([1.0]), 0.9)
    assert upper[0, 1, 0] / upper[0, 0, 0] == pytest.approx(np.exp(-0.02 * 0.1))


class _SlowRanges:
    """Follows docs/algorithms.md one number at a time."""

    def __init__(self, errors, base, level):
        self.errors, self.base, self.level = errors, base, level
        self.size, self.shift, self.limits = {}, {}, {}
        count, windows, self.steps = errors.values.shape
        self.ids, self.windows = range(count), range(windows)
        for now in self.windows:
            for step in range(self.steps):
                self._measure(now, step)
            if now >= errors.seeds:
                self._limit(now)

    def _known(self, now, step, ids):
        """Yields the series, window and error that this window may use."""
        for name in ids:
            for past in self.windows:
                value = self.errors.values[name, past, step]
                published = self.errors.published[name, past, step]
                usable = published < self.errors.origins[now].to_datetime64()
                if now < self.errors.seeds:
                    usable = past < self.errors.seeds and past != now
                if usable and not np.isnan(value):
                    yield name, past, value

    def _measure(self, now, step):
        first = self.errors.values[:, : self.errors.seeds, step]
        usual = np.nanmean(np.abs(first) / self.base[:, None])
        known = list(self._known(now, step, self.ids))
        weight = {past: 0.5 ** (abs(now - past) / 10) for past in self.windows}
        ratios = [weight[w] * abs(e) / self.base[i] for i, w, e in known]
        common = sum(ratios) + 20 * usual
        common /= sum(weight[w] for _, w, _ in known) + 20
        for name in self.ids:
            own = list(self._known(now, step, [name]))
            total = sum(weight[w] for _, w, _ in own) + 2
            summed = sum(weight[w] * abs(e) for _, w, e in own)
            summed += 2 * self.base[name] * common
            self.size[name, now, step] = summed / total
            self.shift[name, now, step] = sum(
                0.02 * ((not low <= e <= high) - (1 - self.level))
                for _, w, e in own
                if w >= self.errors.seeds
                for low, high in [self.limits[name, w, step]]
            )

    def _limit(self, now):
        ratios = sorted(
            error / self.size[name, past, step]
            for step in range(self.steps)
            for name, past, error in self._known(now, step, self.ids)
        )
        rank = int(np.ceil((len(ratios) + 1) * (1 + self.level) / 2))
        for name in self.ids:
            for step in range(self.steps):
                cell = name, now, step
                width = self.size[cell] * np.exp(self.shift[cell])
                self.limits[cell] = width * np.array(
                    [ratios[-rank], ratios[rank - 1]]
                )


def test_equals_a_slow_loop_with_late_and_missing_outcomes(monkeypatch):
    # The limits for odd ratios are off, since they could hide a difference.
    monkeypatch.setattr(scaled, "limited", lambda found, *_: found)
    rng = np.random.default_rng(5)
    base = np.array([1.0, 4.0, 0.3])
    values = rng.normal(size=(3, 30, 2)) * base[:, None, None]
    values[:, 18:] *= 3
    values[rng.uniform(size=values.shape) < 0.1] = np.nan
    late = rng.integers(0, 6, values.shape)
    late[:, :8] = 0
    dates = pd.date_range("2025-01-01", periods=30)
    published = dates.to_numpy()[None, :, None] + late * np.timedelta64(1, "D")
    errors = _live_ranges.Errors(
        pd.Index(["a", "b", "c"]), dates, values, published, 8
    )
    lower, upper = _live_ranges.offsets(errors, base, 0.9)
    slow = _SlowRanges(errors, base, 0.9).limits
    for (name, window, step), limits in slow.items():
        fast = lower[name, window - 8, step], upper[name, window - 8, step]
        np.testing.assert_allclose(fast, limits)


def test_report_gives_the_counts_and_the_reason():
    days = pd.date_range("2025-01-01", periods=5)
    rows = pd.DataFrame({"origin": days, "ds": days, "lower": -1.0})
    rows["upper"] = [1.0, 1.0, 1.0, 1.0, 1.4]
    rows["actual"] = [0.0, 0.0, 3.0, 0.0, np.nan]
    rows["inside"] = [True, True, False, True, pd.NA]
    assert _live_ranges.explain(rows, 0.9) == (
        "3 of 4 outcomes (75%) were inside their 90% ranges. Ranges are 20% "
        "wider than at the start, because 25% of the outcomes on the last 4 "
        "dates missed, more than the planned 10%."
    )
    rows["upper"] = 1.0
    assert "barely changed" in _live_ranges.explain(rows, 0.9)


def test_explains_what_is_missing():
    data = _panel()
    model = {"day": forecast.seasonal(1)}
    fitted = forecast.Predictor(2).fit(data, model, windows=3)
    live = LivePredictor(fitted)
    with pytest.raises(ValueError, match="Call predict first"):
        live.ranges()
    live.predict()
    assert "No outcome has arrived yet" in live.range_report()
    with pytest.raises(ValueError):
        live.ranges(1.5)
    bare = LivePredictor(forecast.Predictor(2).fit_single(data, model["day"]))
    bare.predict()
    with pytest.raises(ValueError, match="windows=5"):
        bare.ranges()
