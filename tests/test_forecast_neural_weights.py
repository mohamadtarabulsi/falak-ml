# SPDX-License-Identifier: SUL-1.0
"""Observation weighting for pooled and single-series neural forecasts."""

import pathlib
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast

torch = pytest.importorskip("torch")
weighting = pytest.importorskip("falak_ml.forecast._neural_weights")


def _history():
    dates = pd.date_range("2025-01-01", periods=13)
    return pd.DataFrame(
        {
            "unique_id": [17] * 13 + [21] * 11,
            "ds": [*dates, *dates[2:]],
            "y": np.arange(24) % 7 + 2,
            "cost": np.arange(24, dtype=float) % 4,
        }
    )


def _recipe(name="gru", *, epochs=1, **kwargs):
    return forecast.neural(
        name, epochs=epochs, context=3, block_size=2, hidden_size=6, **kwargs
    )


def test_overlapping_lead_weights_and_singleton_batches():
    """Zero-only windows, padding and context do not affect normalization."""
    grid = SimpleNamespace(
        lengths=np.array([6, 5]),
        weights=np.array([[9, 9, 0, 0, 1, 2], [0, 9, 9, 0, 2, 0]], dtype=float),
    )
    starts = np.array([[True, True, True], [False, True, True]])
    active, windows = weighting.batches(grid, 6, 2, 2, starts)
    assert active.tolist() == [1, 2, 4, 5]
    rows = active // 3, active % 3
    assert windows[rows].tolist() == [[0, 1], [1, 2], [0, 2], [2, 0]]
    # These two singleton updates should retain their relative importance.
    losses = torch.ones(1, 2)
    assert weighting.mean(losses, windows, (0, 1)).item() == 0.5
    assert weighting.mean(losses, windows, (0, 2)).item() == 1.5
    quantiles = torch.tensor([[[1.0, 3.0], [2.0, 6.0]]])
    assert weighting.mean(quantiles, windows, (0, 2)).item() == 5


@pytest.mark.parametrize(
    "name,family",
    [
        ("gru", None),
        ("tft", "quantile"),
        ("simple_feedforward", "gaussian"),
        ("deepar", "student_t"),
        ("wavenet", "poisson"),
        ("deepar", "negative_binomial"),
        ("deepar", "quantile"),
    ],
)
def test_loss_families_respect_weights(name, family):
    """Constant weights preserve predictions but masking targets matters."""
    data = _history().iloc[:13].drop(columns="unique_id")
    recipe = _recipe(name, epochs=2, likelihood=family)
    history = data[["ds", "y"]]
    expected = recipe.fit(history).predict(history, horizon=2)
    uniform = recipe.fit(data.assign(cost=7), sample_weight="cost")
    pd.testing.assert_frame_equal(
        uniform.predict(history, horizon=2), expected, check_exact=True
    )
    fitted = recipe.fit(data, sample_weight="cost")
    actual = fitted.predict(history, horizon=2)
    assert np.isfinite(actual.prediction).all()
    assert not np.array_equal(expected.prediction, actual.prediction)


def test_validation_mae_matches_independent_rollout():
    """Score each held-out point exactly once, with its own weight."""
    data = _history().sample(frac=1, random_state=21)
    data.index = [0] * len(data)
    fitted = _recipe(validation_windows=2, batch_size=1).fit(
        data, sample_weight="cost"
    )
    prefix = data[data.ds.dt.day < 10]
    fixed = _recipe(batch_size=1).fit(prefix, sample_weight="cost")
    predictions = []
    for start in (10, 12):
        available = data[data.ds.dt.day < start].drop(columns="cost")
        predictions.append(fixed.predict(available, horizon=2))
    joined = pd.concat(predictions).merge(
        data.astype({"unique_id": str}), on=["unique_id", "ds"], validate="1:1"
    )
    assert len(joined) == 8
    expected = np.average(
        abs(joined.prediction - joined.y), weights=joined.cost
    )
    assert fitted.training.validation_mae == pytest.approx([expected])


def test_publication_gap_and_validation_do_not_scale_training():
    """Exclude unpublished targets and held-out costs from the optimizer."""
    data = _history()
    data["available_at"] = data.ds
    gap = data.ds.dt.day == 9
    data.loc[gap, "available_at"] = pd.Timestamp("2025-01-10")
    recipe = _recipe(validation_windows=2)
    fitted = recipe.fit(data, sample_weight="cost")
    changed = data.copy()
    changed.loc[gap, "cost"] = 1e308
    changed.loc[data.ds.dt.day == 13, "cost"] = 1e300
    other = recipe.fit(changed, sample_weight="cost")
    assert fitted.training.validation_mae != other.training.validation_mae
    pd.testing.assert_frame_equal(
        fitted.predict(data, horizon=1),
        other.predict(data, horizon=1),
        check_exact=True,
    )


def test_unreleased_tail_does_not_require_weights(tmp_path):
    """Match only the retained prefix and keep weights out of inference."""
    data = _history().iloc[:13].copy()
    data["available_at"] = data.ds
    data.loc[12, "available_at"] = pd.Timestamp("2025-01-14")
    data.loc[12, "cost"] = np.nan
    path = tmp_path / "sales.csv"
    data.to_csv(path, index=False)
    fitted = _recipe().fit(path, sample_weight="cost")
    archive = tmp_path / "model.npz"
    fitted.save(archive)
    original = _recipe().fit(data.iloc[:-1], sample_weight="cost")
    history = data.iloc[:-1].drop(columns="cost")
    pd.testing.assert_frame_equal(
        forecast.load_neural(archive).predict(history, horizon=2),
        original.predict(history, horizon=2),
        check_exact=True,
    )


def test_checkpoint_ties_weights_to_the_correct_target(tmp_path):
    """Resume with reordered rows, reject changed weights."""
    data = _history()
    state = tmp_path / "epoch.npz"
    options = dict(checkpoint=state, sample_weight="cost")
    _recipe(validation_windows=1).fit(data, **options)
    recipe = _recipe(validation_windows=1, epochs=3)
    resumed = recipe.fit(data.iloc[::-1], resume=True, **options)
    full = recipe.fit(data, sample_weight="cost")
    assert resumed.training == full.training
    pd.testing.assert_frame_equal(
        resumed.predict(data, horizon=2), full.predict(data, horizon=2)
    )
    data.loc[10, "cost"] += 1
    with pytest.raises(ValueError, match="Changed: values, weights or"):
        recipe.fit(data, resume=True, **options)


def test_the_guide_gives_every_series_the_same_influence():
    """Runs the recipe of the guide and adds up the weight of each series."""
    root = pathlib.Path(__file__).parents[1]
    guide = (root / "docs/neural-weights.md").read_text(encoding="utf-8")
    section = guide.split("## Give every series the same influence")[1]
    code = section.split("```python")[1].split("```")[0]
    data = pd.read_csv(root / "examples/daily.csv", parse_dates=["ds"])
    names = {"data": data.assign(cost=1.0), "forecast": forecast}
    exec(code, names)  # pylint: disable=exec-used
    windows = names["direct"].training_dataset(
        names["panel"], sample_weight="share"
    )
    total = [window["weight"].sum().item() for window in windows]
    share = pd.Series(total).groupby(windows.index["unique_id"].to_numpy())
    assert share.size().to_dict() == {"east": 64, "west": 33}
    assert share.sum()["east"] == pytest.approx(share.sum()["west"])


@pytest.mark.parametrize("value", [-1, np.nan, np.inf, "abc"])
def test_invalid_observation_weights(value):
    """Require finite, nonnegative real values on every retained row."""
    with pytest.raises(ValueError, match="weight|cost"):
        _recipe().fit(_history().assign(cost=value), sample_weight="cost")


@pytest.mark.parametrize("column", ["", "absent", "y", "ds", True, "cost"])
def test_weight_must_be_distinct(column):
    """Reject missing, reserved and feature columns."""
    with pytest.raises(ValueError, match="weight"):
        _recipe().fit(_history(), past=["cost"], sample_weight=column)


@pytest.mark.parametrize("split", ["training", "validation"])
def test_positive_mass_required_per_split(split):
    """Context rows and validation rows cannot rescue a zero training mass."""
    data = _history()
    mask = data.ds.dt.day >= 12
    if split == "training":
        mask = ~mask & (data.groupby("unique_id").cumcount() >= 3)
    data.loc[mask, "cost"] = 0
    with pytest.raises(ValueError, match=split):
        _recipe(validation_windows=1).fit(data, sample_weight="cost")
