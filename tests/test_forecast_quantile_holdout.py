# SPDX-License-Identifier: SUL-1.0
"""Independent scoring of a fixed quantile forecast on subsequent releases."""

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestRegressor

from falak_ml import forecast


def _fit(**options):
    dates = pd.date_range("2025-01-01", periods=30)
    values = np.arange(len(dates), dtype=float)
    history = pd.DataFrame({"ds": dates, "y": values})
    data = pd.concat(
        [
            history.assign(unique_id="a"),
            history.assign(unique_id="b", y=10 * values),
        ],
        ignore_index=True,
    )
    forest = RandomForestRegressor(n_estimators=4, random_state=10)
    return forecast.auto_quantiles(
        data,
        models={
            "trees": forecast.forest_quantiles(estimator=forest),
            "paths": forecast.forest_samples(estimator=forest, samples=12),
        },
        horizon=(1, 3),
        windows=3,
        step=1,
        min_samples=1,
        **options,
    )


@pytest.fixture(scope="module", name="result")
def _result():
    return _fit(horizon_weight=(1, 0, 2))


def _labels():
    # Deliberately shuffle keys and repeat the input index.
    return pd.DataFrame(
        {
            "ds": ["2025-02-02", "2025-01-31", "2025-02-02", "2025-01-31"],
            "unique_id": ["b", "a", "a", "b"],
            "y": [211.0, 32.0, 30.0, 278.0],
        },
        index=[8, 3, 8, 3],
    )


def _loss(rows):
    errors = rows["actual"] - rows["prediction"]
    values = np.maximum(
        errors * rows["quantile"], errors * (rows["quantile"] - 1)
    )
    weights = np.where(rows["horizon"] == 1, 1, 2)
    pinball = np.average(values, weights=weights)
    return pinball, 2 * pinball / np.average(
        rows["actual"].abs(), weights=weights
    )


@pytest.mark.parametrize(
    "by", [(), ("horizon",), ("unique_id",), ("unique_id", "horizon")]
)
def test_forecast_issued_before_labels(result, by):
    """Ranks the losing candidates and the ensemble on the same grid."""
    board = result.leaderboard.copy()
    labels = _labels()
    rows = result.predictions(labels)
    scores = result.evaluate(labels, by=by)
    assert set(rows["model"]) == {"paths", "trees", "quantile_ensemble"}
    assert set(scores["model"]) == set(board["model"])
    assert len(scores) == 3 * 2 ** len(by)
    assert len(rows) == len(labels) * 3 * 3
    assert (
        rows.loc[(rows["unique_id"] == "b") & (rows["horizon"] == 3), "actual"]
        .eq(211)
        .all()
    )
    for _, score in scores.iterrows():
        group = rows[rows["model"] == score["model"]]
        for key in by:
            group = group[group[key] == score[key]]
        loss, wql = _loss(group)
        assert score["n"] == 4 // 2 ** len(by)
        assert score["pinball"] == pytest.approx(loss)
        assert score["wql"] == pytest.approx(wql)
    pd.testing.assert_frame_equal(board, result.leaderboard)


def test_archive(result, tmp_path):
    """No new training occurs when scoring saved forecasts."""
    path = tmp_path / "sales.falak"
    result.save(path)
    restored = forecast.AutoQuantiles.load(path)
    labels = _labels()
    pd.testing.assert_frame_equal(
        result.predictions(labels), restored.predictions(labels)
    )
    pd.testing.assert_frame_equal(
        result.evaluate(labels), restored.evaluate(labels)
    )
    high = labels.assign(y=99999)
    assert restored.predictions(labels)["prediction"].equals(
        restored.predictions(high)["prediction"]
    )
    assert not restored.evaluate(high).equals(result.evaluate(labels))


def test_zero_weight_macro():
    """Scores only active leads and averages normalized losses by series."""
    result = _fit(average="macro", horizon_weight=(0, 0, 1), ensemble=False)
    labels = _labels()
    assert set(result.predictions(labels)["horizon"]) == {1, 3}
    parts = result.evaluate(labels, by=("unique_id", "horizon"))
    assert parts["horizon"].eq(3).all()
    scores = result.evaluate(labels)
    assert scores["n"].eq(2).all()
    assert scores["wql"].is_monotonic_increasing
    for row in scores.itertuples():
        ratios = parts.loc[parts["model"] == row.model, "wql"]
        assert row.wql == pytest.approx(ratios.mean())
    with pytest.raises(ValueError, match="positive absolute target"):
        result.evaluate(labels.assign(y=0.0))


def test_releases(result):
    """Requires every outcome strictly before a supplied scoring cutoff."""
    labels = _labels()
    with pytest.raises(ValueError, match="released before as_of"):
        result.evaluate(labels, as_of="2025-02-02T23:59:59.999999999")
    outcome = result.predictions(labels, as_of="2025-02-03")
    assert outcome["available_at"].max() == pd.Timestamp(
        "2025-02-02T23:59:59.999999999"
    )
    delayed = labels.assign(available_at="2025-02-05T03:00:00+03:00")
    with pytest.raises(ValueError, match="released before as_of"):
        result.evaluate(delayed, as_of="2025-02-05")
    assert not result.evaluate(delayed, as_of="2025-02-06").empty
    with pytest.raises(ValueError, match="precede"):
        result.predictions(labels.assign(available_at="2025-01-01"))


def test_invalid_outcomes(result):
    """Rejects partial scores, ambiguous outcomes and off-grid observations."""
    labels = _labels()
    for invalid in [
        labels.iloc[1:],
        labels.iloc[[0, 0, 2, 3]],
        pd.concat([labels, labels]),
    ]:
        with pytest.raises(ValueError, match="one outcome"):
            result.predictions(invalid)
    with pytest.raises(ValueError, match="complete y"):
        result.predictions(labels.assign(y=np.nan))
    with pytest.raises(ValueError, match="match the forecast"):
        result.predictions(labels.replace("2025-02-02", "2025-02-01"))
    with pytest.raises(ValueError, match="unique_id"):
        result.evaluate(labels, by=("model",))
    with pytest.raises(ValueError, match="distinct names"):
        result.evaluate(labels, by=("horizon", "horizon"))
