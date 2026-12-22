# SPDX-License-Identifier: SUL-1.0
"""Verify joint path scores, mixtures and coupled VARIMA simulations."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast.joint import joint_scores
from falak_ml.forecast.joint import mix_samples
from falak_ml.forecast.joint import sample_quantiles
from falak_ml.forecast.vector import varima_samples


def _opposites():
    """Returns models with identical marginals but opposite dependence."""
    return pd.DataFrame(
        {
            "model": np.repeat(["together", "opposite"], 4),
            "unique_id": ["a", "a", "b", "b"] * 2,
            "ds": pd.Timestamp("2025-01-01"),
            "origin": pd.Timestamp("2025-01-01"),
            "available_at": pd.Timestamp("2025-01-01"),
            "horizon": 1,
            "actual": 1.0,
            "reference": 0.0,
            "sample": [0, 1] * 4,
            "prediction": [1.0, -1.0] * 3 + [-1.0, 1.0],
        }
    )


def _panel():
    """Generates paired responses with correlated shocks."""
    values = np.random.default_rng(0).normal(size=(50, 2))
    values[:, 1] += 0.25 * values[:, 0]
    return pd.DataFrame(
        {
            "unique_id": np.tile(["a", "b"], len(values)),
            "ds": np.repeat(
                pd.date_range("2025-01-01", periods=len(values)), 2
            ),
            "y": values.ravel(),
        }
    )


def test_joint_scores_distinguish_identical_marginal_forecasts():
    rows = _opposites().sample(frac=1, random_state=0)
    scores = joint_scores(rows).set_index("model")
    assert (scores["n_components"] == 2).all()
    assert (scores["n"] == 1).all()
    assert scores.at["together", "energy"] == pytest.approx(0)
    assert scores.at["opposite", "energy"] == pytest.approx(2 - 2**0.5)
    assert scores.at["together", "variogram"] == 0
    assert scores.at["opposite", "variogram"] == pytest.approx(2.0)
    marginal = joint_scores(rows, by=("unique_id", "horizon"))
    assert len(marginal) == 4
    assert (marginal["energy"] == 0).all()
    assert marginal["variogram"].isna().all()


def test_blockwise_energy_matches_complete_matrix():
    samples = mix_samples(
        _opposites(), {"opposite": 0.5, "together": 0.5}, num_samples=515
    )
    paths = samples.pivot(
        index="sample", columns="unique_id", values="prediction"
    ).to_numpy()
    distances = np.linalg.norm(paths[:, None, :] - paths[None, :, :], axis=-1)
    expected = np.linalg.norm(
        paths - 1, axis=-1
    ).mean() - 0.5 * distances.sum() / (515 * 514)
    assert joint_scores(samples)["energy"].item() == pytest.approx(expected)


def test_interpolated_quantiles_preserve_metadata():
    quantiles = sample_quantiles(_opposites(), [0.75, 0.25])
    assert "sample" not in quantiles
    assert quantiles["reference"].eq(0).all()
    assert (quantiles["prediction"] == 2 * quantiles["quantile"] - 1).all()
    assert len(forecast.distribution_scores(quantiles)) == 4


def test_joint_release_cutoff_checks_last_member_at_each_origin():
    rows = _opposites()
    rows.loc[rows["unique_id"] == "b", "available_at"] = pd.Timestamp(
        "2025-01-02"
    )
    with pytest.raises(ValueError, match="No complete"):
        joint_scores(rows, as_of="2025-01-02")
    result = joint_scores(rows, by=("unique_id",), as_of="2025-01-02")
    assert list(result["unique_id"]) == ["a", "a"]
    assert len(joint_scores(rows, as_of="2025-01-03")) == 2


def test_whole_path_mixture_provenance_across_multiple_origins():
    models = {
        "levels": varima_samples(num_samples=12),
        "changes": varima_samples((1, 1, 0), num_samples=9),
    }
    forecasts = forecast.probabilistic(
        _panel(), models, horizon=3, windows=3, step=1
    )
    weights = {"levels": 1e308, "changes": 1e308}
    rows = mix_samples(forecasts, weights, num_samples=20)
    repeated = mix_samples(
        forecasts.sample(frac=1, random_state=10), weights, num_samples=20
    )
    pd.testing.assert_frame_equal(rows, repeated)
    choices = rows.groupby(["origin", "sample"])[
        ["source_model", "source_sample"]
    ].nunique()
    assert choices.eq(1).all().all()
    assert set(rows["source_model"]) == set(models)
    keys = ["origin", "unique_id", "ds", "source_model", "source_sample"]
    source = forecasts.rename(
        columns={"model": "source_model", "sample": "source_sample"}
    )
    joined = rows.merge(source, how="left", on=keys, validate="many_to_one")
    np.testing.assert_array_equal(
        joined["prediction_x"], joined["prediction_y"]
    )
    result = joint_scores(rows)
    assert result["n"].item() == 3
    assert result["n_components"].item() == 6
    assert len(joint_scores(rows, by=("origin", "horizon"))) == 9


@pytest.mark.parametrize("difference", [0, 1])
@pytest.mark.parametrize("length", [1, 3])
def test_bootstrap_matches_raw_ols_recurrence(difference, length):
    panel = _panel()
    model = varima_samples(
        (1, difference, 0), num_samples=12, seed=12, block_length=length
    )
    rows = forecast.probabilistic(panel, {"vector": model}, horizon=5)
    values = panel["y"].to_numpy().reshape(-1, 2)
    data = np.diff(values, n=difference, axis=0)
    inputs = np.column_stack((np.ones(len(data) - 1), data[:-1]))
    weights = np.linalg.lstsq(inputs, data[1:], rcond=None)[0]
    errors = data[1:] - inputs @ weights
    errors -= errors.mean(axis=0)
    rng = np.random.default_rng(12)
    previous = np.tile(data[-1], (12, 1))
    expected = []
    start = None
    for step in range(5):
        if step % length == 0:
            start = rng.integers(len(errors), size=12)
        index = (start + step % length) % len(errors)
        previous = (
            np.column_stack((np.ones(12), previous)) @ weights + errors[index]
        )
        expected.append(previous)
    if difference:
        expected = np.cumsum(expected, axis=0) + values[-1]
    ordered = rows.sort_values(["horizon", "sample", "unique_id"])
    np.testing.assert_allclose(
        ordered["prediction"].to_numpy().reshape(5, 12, 2), expected, atol=1e-12
    )


def test_delayed_releases_do_not_enter_ma_simulation():
    panel = _panel()
    panel["available_at"] = panel["ds"] + np.timedelta64(2, "D")
    model = varima_samples((0, 0, 1), alpha=1.0, num_samples=10)
    original = forecast.probabilistic(panel, {"ma": model}, horizon=3)
    assert (original["bridge"] == 2).all()
    panel.loc[panel.index[-4:], "y"] = 999
    new = forecast.probabilistic(panel, {"ma": model}, horizon=3)
    pd.testing.assert_frame_equal(new, original)


def test_unsupported_block_and_seed():
    with pytest.raises(ValueError, match="block_length"):
        forecast.probabilistic(
            _panel(), {"x": varima_samples(block_length=50)}, horizon=1
        )
    with pytest.raises(ValueError, match="seed"):
        varima_samples(seed=True)


@pytest.mark.parametrize(
    "weights",
    [
        None,
        {},
        {"together": 1},
        {"together": 1, "opposite": False},
        {"together": 0, "opposite": 0},
        {"together": 1, "opposite": np.inf},
        {"together": -1, "opposite": 1},
    ],
)
def test_invalid_mixture_weights(weights):
    with pytest.raises(ValueError, match="weights"):
        mix_samples(_opposites(), weights)


def test_reject_ambiguous_inputs():
    rows = _opposites()
    with pytest.raises(ValueError, match="matching dates"):
        joint_scores(rows.iloc[:-2])
    with pytest.raises(ValueError, match="grouping"):
        joint_scores(rows, by=("origin", "origin"))
    with pytest.raises(ValueError, match="name"):
        mix_samples(rows, {}, name="")
    with pytest.raises(ValueError, match="quantile"):
        sample_quantiles(rows, None)
    with pytest.raises(ValueError, match="sample paths"):
        joint_scores(rows.rename(columns={"sample": "quantile"}))
    with pytest.raises(ValueError, match="distribution labels"):
        joint_scores(rows.iloc[:-1])


def test_reject_missing_and_misaligned_components():
    rows = _opposites()
    other = rows.assign(
        horizon=2,
        ds=pd.Timestamp("2025-01-02"),
        available_at=pd.Timestamp("2025-01-03"),
    )
    with pytest.raises(ValueError, match="complete"):
        joint_scores(pd.concat([rows, other[other["unique_id"] == "a"]]))
    other.loc[other["unique_id"] == "a", "ds"] = pd.Timestamp("2025-01-03")
    with pytest.raises(ValueError, match="aligned"):
        joint_scores(pd.concat([rows, other]))
    repeated = rows.assign(
        ds=pd.Timestamp("2025-01-02"), available_at=pd.Timestamp("2025-01-03")
    )
    new_origin = repeated.assign(origin=pd.Timestamp("2025-01-02"), actual=2.0)
    with pytest.raises(ValueError, match="Inconsistent"):
        joint_scores(pd.concat([repeated, new_origin]))


def test_scores_remain_finite_for_large_averages():
    rows = _opposites().assign(prediction=1.1e308, actual=0.0)
    later = rows.assign(
        origin=pd.Timestamp("2025-01-02"),
        ds=pd.Timestamp("2025-01-02"),
        available_at=pd.Timestamp("2025-01-02"),
    )
    scores = joint_scores(pd.concat([rows, later]))
    np.testing.assert_allclose(scores["energy"], 1.1e308 * 2**0.5)
    narrow = rows["prediction"].where(rows["sample"] == 0, -1.1e308)
    scores = joint_scores(rows.assign(prediction=narrow), by=("unique_id",))
    np.testing.assert_allclose(scores["energy"], 0, atol=1e294)
    with pytest.raises(ValueError, match="float64"):
        joint_scores(rows.assign(actual=-1.1e308))
