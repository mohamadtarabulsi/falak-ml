# SPDX-License-Identifier: SUL-1.0
"""Out-of-fold odds, prior correction and clipping under covariate shift."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from falak_ml.forecast import estimate_density_ratio


def _features(name, n):
    values = np.arange(n, dtype=float)
    return pd.DataFrame(
        {
            "unique_id": [f"{name}-{i}" for i in range(n)],
            "price": values + (name == "target"),
            "units": values % 3,
        }
    )


def test_matches_out_of_fold_odds_on_unbalanced_panels():
    """Every prediction must exclude its series from scaling and fitting."""
    left = _features("source", 19)
    right = _features("target", 8)
    report = estimate_density_ratio(
        left, right[right.columns[::-1]], cv=4, clip_quantile=None
    )
    raw = pd.concat([left, right], ignore_index=True)
    features = raw[["price", "units"]].to_numpy()
    labels = (report.domain == "target").to_numpy()
    assert list(report.unique_id) == list(raw.unique_id)
    np.testing.assert_array_equal(report.density_ratio, report.weight)
    for fold in range(4):
        train = (report.fold != fold).to_numpy()
        scaler = StandardScaler().fit(features[train])
        model = LogisticRegression(max_iter=1000, tol=1e-10).fit(
            scaler.transform(features[train]), labels[train]
        )
        predictions = model.predict_proba(scaler.transform(features[~train]))
        ratio = predictions[:, 1] / predictions[:, 0]
        ratio *= np.sum(~labels[train]) / np.sum(labels[train])
        np.testing.assert_allclose(
            report.target_probability[~train], predictions[:, 1]
        )
        np.testing.assert_allclose(report.weight[~train], ratio)


@pytest.mark.parametrize("estimator", ["logistic", "gradient_boosting"])
def test_only_caps_source_weights(estimator):
    """Target mass remains visible if a series has little overlap."""
    left = _features("source", 20)
    right = _features("target", 10)
    result = estimate_density_ratio(
        left, right, estimator=estimator, clip_quantile=0.5
    )
    source = result[result.domain == "source"]
    target = result[result.domain == "target"]
    assert (source.density_ratio > source.weight).any()
    assert source.weight.max() == pytest.approx(source.density_ratio.median())
    np.testing.assert_array_equal(target.weight, target.density_ratio)
    assert (result.weight > 0).all()
    pd.testing.assert_frame_equal(
        result,
        estimate_density_ratio(
            left, right, estimator=estimator, clip_quantile=0.5
        ),
    )


@pytest.mark.parametrize("estimator", ["logistic", "gradient_boosting"])
def test_constant_features_have_unit_ratio(estimator):
    """The class proportions are not evidence for covariate shift."""
    left = _features("source", 17).assign(price=2, units=1)
    right = _features("target", 9).assign(price=2, units=1)
    result = estimate_density_ratio(left, right, estimator=estimator, cv=3)
    np.testing.assert_allclose(result.weight, 1, rtol=1e-6)


@pytest.mark.parametrize(
    "options,match",
    [
        ({"cv": 1}, "cv"),
        ({"cv": 11}, "cv"),
        ({"cv": True}, "cv"),
        ({"estimator": "knn"}, "estimator"),
        ({"clip_quantile": True}, "clip_quantile"),
        ({"clip_quantile": 1.1}, "clip_quantile"),
        ({"clip_quantile": 0}, "clip_quantile"),
        ({"clip_quantile": np.nan}, "clip_quantile"),
    ],
)
def test_invalid_settings(options, match):
    """Rejects invalid fold and trimming choices."""
    with pytest.raises(ValueError, match=match):
        estimate_density_ratio(
            _features("a", 10), _features("b", 10), **options
        )


@pytest.mark.parametrize(
    "change,match",
    [
        (lambda x: x.drop(columns="units"), "matching"),
        (lambda x: x.drop(columns="unique_id"), "unique_id"),
        (lambda x: x.assign(unique_id="b"), "unique_id"),
        (lambda x: x.assign(unique_id=None), "unique_id"),
        (lambda x: x.assign(price=np.nan), "finite"),
        (lambda x: x.assign(units=np.inf), "finite"),
        (lambda x: x.assign(units="2"), "numeric"),
        (lambda x: x.assign(price=1 + 3j), "numeric"),
        (lambda x: x.rename(columns={"units": "price"}), "distinct"),
        (lambda _: _features("source", 10), "disjoint"),
    ],
)
def test_invalid_panels(change, match):
    """Reports invalid IDs and covariates before fitting any classifier."""
    with pytest.raises(ValueError, match=match):
        estimate_density_ratio(
            _features("source", 10), change(_features("b", 10))
        )
