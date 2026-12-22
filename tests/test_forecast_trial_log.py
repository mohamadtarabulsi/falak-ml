# SPDX-License-Identifier: SUL-1.0
"""Check that the log counts every choice and can't quietly lose one."""

import decimal
import functools
import sqlite3
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn import linear_model

from falak_ml import forecast
from falak_ml.forecast import _trial_settings
from falak_ml.stats import dsr_pbo

_DAYS = pd.bdate_range("2024-01-01", periods=90)


def _prices(seed=0, days=_DAYS):
    rng = np.random.default_rng(seed)
    walks = np.exp(rng.normal(0, 0.01, (2, len(days))).cumsum(axis=1))
    return pd.concat(
        pd.DataFrame({"unique_id": name, "ds": days, "y": 100 * walk})
        for name, walk in zip("AB", walks, strict=True)
    )


def _ridge(alpha=1.0, lags=(1, 2)):
    return forecast.regression(
        linear_model.Ridge(alpha), lags=lags, calendar=False
    )


def _backtest(data, models):
    return forecast.backtest(data, models, horizon=1, windows=3, freq="B")


@pytest.fixture(name="log")
def _log(tmp_path):
    return forecast.TrialLog(tmp_path / "trials.db")


def test_counts_settings_once_across_names_data_and_restarts(log, tmp_path):
    prices = _prices()
    with log:
        _backtest(prices, {"first": _ridge(), "second": _ridge(5.0)})
        assert log.count == 2
        # A new name, a repeat or another day of data isn't a new idea.
        _backtest(prices.iloc[:-1].iloc[:89], {"renamed": _ridge()})
        assert log.count == 2
        _backtest(prices, {"third": _ridge(lags=(1, 3))})
        assert log.count == 3
    _backtest(prices, {"unrecorded": _ridge(9.0)})
    assert log.count == 3
    table = log.table()
    assert table.model.tolist() == ["first", "second", "renamed", "third"]
    assert table.settings[0] == table.settings[2]
    assert table.data[0] == table.data[1] != table.data[2]
    assert table.origins.tolist() == [3] * 4 and table.rows[0] == 180
    code = (
        "import sys; from falak_ml import forecast; "
        "print(forecast.TrialLog(sys.argv[1]).count)"
    )
    output = subprocess.run(
        [sys.executable, "-c", code, tmp_path / "trials.db"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert output.stdout.strip() == "3"


def test_records_predictors_searches_and_polars(log):
    prices = _prices()
    with log:
        forecast.Predictor(2, freq="B").fit(prices, windows=3)
        names = {"ridge", "extra_trees", "naive", "seasonal"}
        assert set(log.table().model) == names
        mae = log.table().set_index("model").mae
        naive = _backtest(prices, {"naive": forecast.seasonal(1)})
        error = (naive.actual - naive.prediction).abs().mean()
        assert log.table().mae.iloc[-1] == pytest.approx(error)
        assert mae.gt(0).all()
        before = log.count
        forecast.tune_predictor(
            prices,
            forecast.Predictor(1, freq="B"),
            suggest=forecast.auto_search("ridge", differences=False),
            windows=2,
            trials=3,
        )
        assert before < log.count <= before + 3
        polars = pytest.importorskip("polars")
        before = log.count
        forecast.polars_run(
            polars.from_pandas(prices),
            horizon=1,
            windows=2,
            freq="B",
            lags=[1, 2],
        )
        assert log.count == before + 1


def test_trading_rules_multiply_and_costs_do_not(log):
    prices = _prices()
    bars = prices.rename(columns={"y": "close"})
    models = {"ridge": _ridge(), "same": forecast.seasonal(1)}
    rows = _backtest(prices, models).query("horizon == 1")

    def bold(rows, limit=0.001):
        move = rows.prediction / rows.reference - 1
        return np.where(move.abs() > limit, np.sign(move), 0)

    with log:
        _backtest(prices, models)
        for spread in (0.0, 0.001):
            forecast.score_after_costs(rows, bars, spread=spread)
        assert log.count == 2
        for limit in (0.001, 0.002):
            rule = functools.partial(bold, limit=limit)
            result = forecast.score_after_costs(rows, bars, signal=rule)
    assert log.count == 2 * 3
    returns = log.returns()
    assert returns.index.tolist() == result.returns.index.tolist()
    # Equal positions keep one column even when their costs differ.
    assert returns.shape[1] == len(
        {column for column in map(tuple, returns.T.to_numpy())}
    )


def test_refuses_edits_and_deletions(tmp_path):
    path = tmp_path / "trials.db"
    log = forecast.TrialLog(path)
    for number in range(3):
        log.add("rule", {"threshold": number})
    connection = sqlite3.connect(path)
    for statement in (
        "DELETE FROM trials WHERE id = 3",
        "UPDATE trials SET body = '{}' WHERE id = 1",
    ):
        with pytest.raises(sqlite3.IntegrityError, match="only accepts new"):
            connection.execute(statement)
    connection.executescript("DROP TRIGGER keep_entries")
    connection.execute("DROP TRIGGER keep_values")
    connection.commit()
    saved = connection.execute("SELECT * FROM trials").fetchall()
    for statement, message in (
        ("DELETE FROM trials WHERE id = 3", "The end of"),
        ("DELETE FROM trials WHERE id = 1", "Entry 1 of"),
        ("UPDATE trials SET body = '{}' WHERE id = 2", "Entry 2 of"),
    ):
        connection.execute(statement)
        connection.commit()
        with pytest.raises(ValueError, match=message):
            _ = log.count
        with pytest.raises(ValueError, match=message):
            log.add("another", 1)
        connection.executemany(
            "INSERT OR REPLACE INTO trials VALUES (?, ?, ?)", saved
        )
        connection.commit()
        assert log.count == 3
    connection.close()


def test_no_skill_strategies_fail_the_honest_test(tmp_path):
    """The best of 50 random strategies must not look like a discovery."""
    rng = np.random.default_rng(1)
    dates = pd.bdate_range("2024-01-01", periods=120)
    passed = naive = 0
    for sample in range(12):
        log = forecast.TrialLog(tmp_path / f"{sample}.db")
        trials = pd.DataFrame(rng.normal(0, 0.01, (120, 50)), index=dates)
        # pylint: disable-next=protected-access
        log._append(
            # pylint: disable-next=protected-access
            forecast.trial_log._entry("manual", str(name), None)
            for name in trials
        )
        best = trials[(trials.mean() / trials.std()).idxmax()]
        assert log.count == 50
        passed += log.deflated_sharpe(best) > 0.95
        one = [decimal.Decimal(repr(float(x))) for x in best]
        naive += float(dsr_pbo.compute_dsr(one)) > 0.95
    assert passed == 0 and naive >= 10


def test_overfitting_and_history_needed(log):
    rng = np.random.default_rng(2)
    good = pd.Series(rng.normal(0.004, 0.01, 90), index=_DAYS)
    log.add("good", returns=good)
    for number in range(4):
        noise = rng.normal(-0.001, 0.01, 90)
        log.add("noise", number, returns=pd.Series(noise, index=_DAYS))
    assert log.count == 5
    assert log.returns().shape == (90, 5)
    assert log.overfitting(blocks=6) < 0.1
    needed = log.periods_needed(good)
    assert 5 < needed < 250
    assert log.periods_needed(-good.abs()) is None
    longer = log.periods_needed(good, confidence=0.99)
    assert longer > needed


@pytest.mark.parametrize("trials", [1, 40])
def test_minimum_track_record_inverts_the_deflated_sharpe(trials):
    rng = np.random.default_rng(3)
    base = [decimal.Decimal(str(x)) for x in rng.normal(0.001, 0.01, 60)]
    options = {"n_trials": trials}
    needed = dsr_pbo.minimum_track_record(base, **options)
    moments = {"sharpe": dsr_pbo.sharpe_from_returns(base, periods_per_year=1)}
    skew, kurtosis = dsr_pbo.metrics.population_moments(base)
    moments.update(skew=skew, kurtosis=kurtosis)
    for count, reached in ((needed, True), (needed - 2, False)):
        returns = (base * (count // 60 + 1))[:count]
        score = dsr_pbo.compute_dsr(returns, **moments, **options)
        assert (score >= decimal.Decimal("0.95")) is reached
    with pytest.raises(ValueError, match="confidence"):
        dsr_pbo.minimum_track_record(base, confidence=decimal.Decimal(2))
    with pytest.raises(ValueError, match="four returns"):
        dsr_pbo.minimum_track_record(base[:3])


def test_describes_user_code_by_what_it_does():
    def rule(limit):
        return lambda rows: rows > limit

    def other(limit):
        return lambda rows: rows >= limit

    describe = _trial_settings.describe
    assert describe(rule(1)) == describe(rule(1))
    assert describe(rule(1)) != describe(rule(2))
    assert describe(rule(1))["code"] != describe(other(1))["code"]
    assert describe(forecast.seasonal(1)) != describe(forecast.seasonal(5))
    assert describe({"b": 1, "a": 2.0}) == describe({"a": 2, "b": 1})
    assert describe(np.arange(3)) != describe(np.arange(4))
    loop = {}
    loop["self"] = loop
    assert "nested" in repr(describe(loop))
    assert "partial" in repr(describe(functools.partial(rule, 1)))
    assert "forecast" in repr(describe(forecast.seasonal(1)))


def test_data_label_ignores_row_numbers():
    prices = _prices()
    label = _trial_settings.frame(prices)
    assert _trial_settings.frame(prices.set_index(prices.index + 5)) == label
    changed = prices.assign(y=prices["y"].to_numpy() + 1e-9)
    assert _trial_settings.frame(changed) != label


def test_rejects_returns_that_cannot_be_scored(log):
    with pytest.raises(ValueError, match="finite returns"):
        log.add("broken", returns=pd.Series([np.inf]))
    with pytest.raises(ValueError, match="No returns recorded"):
        log.returns()
