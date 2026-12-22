# SPDX-License-Identifier: SUL-1.0
"""Joint forecasts with mixed inputs and independent transfer fits."""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast.joint_neural import joint_neural, load_joint_neural
from falak_ml.forecast.panel import prepare

torch = pytest.importorskip("torch")

_FIELDS = {
    "known": ["sale"],
    "past": ["traffic"],
    "static": ["area"],
    "categorical": ["kind"],
}


def _data(start=0, size=24, delay=3):
    day = np.tile(np.arange(start, start + size), 2)
    dates = pd.Timestamp("2025-01-01") + pd.to_timedelta(day, unit="D")
    group = np.repeat([0, 1], size)
    return pd.DataFrame(
        {
            "unique_id": np.repeat(["east", "west"], size),
            "ds": dates,
            "available_at": dates + pd.to_timedelta(group * delay, unit="D"),
            "y": np.sin(day + group),
            "sale": (day + group) % 3,
            "known_at": pd.Timestamp("2024-12-01"),
            "area": group + 10,
            "kind": np.where(group, "shop", "warehouse"),
            "traffic": day + 7 * group,
        }
    )


def _plan():
    return _data(24, 5)[["unique_id", "ds", "sale", "known_at"]]


def _recipe(**kwargs):
    return joint_neural(context=4, block_size=2, epochs=2, **kwargs)


@pytest.mark.parametrize("calendar", [False, True])
@pytest.mark.parametrize("architecture", ["gru", "dlinear", "nlinear"])
def test_mixed_delay_and_archive(calendar, architecture, tmp_path):
    """A late component blocks all later observations in both channels."""
    data = _data()
    shuffled = data.sample(frac=1, random_state=27)
    model = _recipe(calendar=calendar, architecture=architecture).fit(
        shuffled, **_FIELDS
    )
    assert model.schema.end == data.ds.max() - pd.Timedelta(days=3)
    assert model.cutoff == data.ds.max()
    kwargs = dict(horizon=5, future=_plan())
    points = model.predict(data, **kwargs)
    assert points["ds"].min() == data.ds.max() + pd.Timedelta(days=1)
    assert len(points) == 10
    path = tmp_path / "fit.npz"
    model.save(path)
    restored = load_joint_neural(path)
    assert restored.schema == model.schema
    edited = data.copy()
    mask = data.ds > model.schema.end
    edited.loc[mask, "y"] = 1e4
    edited.loc[mask, "traffic"] = -10_000
    edited.loc[mask, "kind"] = "unreleased"
    same = _recipe(calendar=calendar, architecture=architecture).fit(
        edited, **_FIELDS
    )
    assert same.schema == model.schema
    pd.testing.assert_frame_equal(points, restored.predict(edited, **kwargs))
    pd.testing.assert_frame_equal(points, same.predict(shuffled, **kwargs))
    kwargs.update(num_samples=11, seed=3)
    pd.testing.assert_frame_equal(
        model.predict_samples(shuffled, **kwargs),
        restored.predict_samples(edited, **kwargs),
    )


def test_observed_only_mask_in_validation():
    """No hidden value can reappear via feedback across a three-day gap."""
    data = _data()
    recipe = _recipe(validation_windows=1)
    fit = recipe.fit(data, **_FIELDS)
    # Last published day 21, validation days 20 and 21. At day 20 only
    # observations up to day 16 are released across both components.
    data.loc[data.ds.dt.day >= 17, "traffic"] = -200_000
    again = recipe.fit(data, **_FIELDS)
    assert fit.training == again.training
    assert fit.schema.digest != again.schema.digest


def test_future_schedule_and_prefix_checks():
    data = _data()
    model = _recipe().fit(data, **_FIELDS)
    plan = _plan()
    base = model.predict(data, future=plan, horizon=5)
    changed = model.predict(data, future=plan.assign(sale=8), horizon=5)
    assert not np.allclose(base.prediction, changed.prediction)
    with pytest.raises(ValueError, match="known_at"):
        model.predict(data, future=plan.assign(known_at=plan.ds), horizon=5)
    with pytest.raises(ValueError, match="history changed"):
        model.predict(data.assign(traffic=0), future=plan, horizon=5)
    invalid = data.copy()
    invalid.loc[0, "area"] = 0
    with pytest.raises(ValueError, match="constant"):
        model.predict(invalid, future=plan, horizon=5)
    with pytest.raises(ValueError, match="unknown category"):
        model.predict(data.assign(kind="other"), future=plan, horizon=5)
    panel = prepare(pd.concat([data, plan], ignore_index=True), known=["sale"])
    with pytest.raises(ValueError, match="predict_samples"):
        model(*panel.window(panel.next_date, 1), freq="D")


@pytest.mark.parametrize("field", ["past", "static", "categorical"])
def test_single_extra_without_calendar(field):
    data = _data()
    fit = _recipe(calendar=False).fit(data, **{field: _FIELDS[field]})
    assert np.isfinite(fit.predict(data, horizon=3)["prediction"]).all()


def test_new_target_order_and_frozen_vocabulary():
    original = _data()
    parent = _recipe().fit(original, **_FIELDS)
    child = _data(25).assign(kind="warehouse")
    replacements = {"east": "new-2", "west": "new-1"}
    child["unique_id"] = child.unique_id.map(replacements)
    with pytest.raises(ValueError, match="allow_new_targets"):
        parent.fine_tune(child)
    smaller = child[child.unique_id == "new-2"]
    with pytest.raises(ValueError, match="same number"):
        parent.fine_tune(smaller, allow_new_targets=True)
    with pytest.raises(ValueError, match="unknown category"):
        parent.fine_tune(child.assign(kind="kiosk"), allow_new_targets=True)
    fit = parent.fine_tune(
        child, allow_new_targets=True, new_only=True, validation_windows=2
    )
    assert fit.cutoff == child.ds.max()
    assert fit.schema.targets == ("new-1", "new-2")
    assert fit.schema.fields == parent.schema.fields
    plan = _data(49, 3)[["unique_id", "ds", "sale", "known_at"]]
    plan["unique_id"] = plan.unique_id.map(replacements)
    assert len(fit.predict(child, horizon=3, future=plan)) == 6


def test_validation_and_cutoff_on_transfer():
    data = _data()
    fit = _recipe().fit(data, **_FIELDS)
    with pytest.raises(ValueError, match="booleans"):
        fit.fine_tune(data, new_only=1)
    with pytest.raises(ValueError, match="prior cutoff"):
        fit.fine_tune(data, validation_windows=1)
    with pytest.raises(ValueError, match="newly released"):
        fit.fine_tune(data, new_only=True)
    old = _data(0, 14)
    child = fit.fine_tune(old)
    assert child.cutoff == fit.cutoff
    with pytest.raises(ValueError, match="origin"):
        child.predict(old, horizon=1, future=_data(14, 1)[_plan().columns])


def test_resumed_transfer_preserves_parent(tmp_path):
    parent = _recipe().fit(_data(0, 10), **_FIELDS)
    data = _data()
    kwargs = dict(horizon=5, future=_plan())
    original = parent.predict(data, **kwargs)
    options = dict(
        epochs=4,
        lr_schedule="plateau",
        validation_windows=1,
        new_only=True,
    )
    expected = parent.fine_tune(data, **options)
    checkpoint = tmp_path / "session.npz"
    first = parent.fine_tune(
        data, checkpoint=checkpoint, callbacks=(lambda _: False,), **options
    )
    assert first.training.epochs_run == 1
    final = parent.fine_tune(
        data, checkpoint=checkpoint, resume=True, **options
    )
    assert final.training == expected.training
    pd.testing.assert_frame_equal(
        final.predict(data, **kwargs), expected.predict(data, **kwargs)
    )
    pd.testing.assert_frame_equal(original, parent.predict(data, **kwargs))
    assert not np.allclose(
        original.prediction, expected.predict(data, **kwargs).prediction
    )


def test_legacy_schema(monkeypatch, tmp_path):
    """Known-only archives from before feature roles remain usable."""
    data = _data()
    model = _recipe().fit(data, known=["sale"])
    convert = dataclasses.asdict

    def legacy(obj):
        values = convert(obj)
        if obj is model.schema:
            for key in ("past", "static", "vocabulary"):
                del values[key]
        return values

    path = tmp_path / "legacy.npz"
    with monkeypatch.context() as patch:
        patch.setattr(dataclasses, "asdict", legacy)
        model.save(path)
    restored = load_joint_neural(path)
    pd.testing.assert_frame_equal(
        model.predict(data, horizon=5, future=_plan()),
        restored.predict(data, horizon=5, future=_plan()),
    )


def test_new_only_omits_replayed_blocks():
    """Older observations outside update contexts cannot change weights."""
    parent = _recipe().fit(_data(0, 13), **_FIELDS)
    data = _data()
    changed = data.copy()
    changed.loc[changed.ds.dt.day <= 8, "y"] += 1e3
    before = parent.fine_tune(data, new_only=True)
    after = parent.fine_tune(changed, new_only=True)
    assert before.training == after.training
    assert before.training != parent.fine_tune(changed).training
    pd.testing.assert_frame_equal(
        before.predict(data, horizon=5, future=_plan()),
        after.predict(changed, horizon=5, future=_plan()),
    )
