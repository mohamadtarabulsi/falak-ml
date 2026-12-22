# SPDX-License-Identifier: SUL-1.0
"""Verifies the order of distributed fits and the holdout calculations."""

import numpy as np
import pandas as pd
import pytest

from benchmarks import m4_distributed
from benchmarks import m4_global


def _split(train, test, monkeypatch):
    events = []

    def read(folder, name):
        assert folder == "demo"
        events.append(name)
        return train if name.endswith("-train") else test

    def predict(client, split, panel, mix, scale):
        assert client == "workers"
        assert split.freq == "D"
        assert panel.groupby("unique_id").size().to_dict() == {"x": 3, "y": 2}
        assert panel.groupby("unique_id").ds.max().nunique() == 1
        events.append((mix, scale))
        return np.array([[5, 6], [13, 8]]), 0.75

    monkeypatch.setattr(m4_global, "read", read)
    monkeypatch.setattr(m4_distributed, "predict", predict)
    return events


def _run(monkeypatch, test, first=(1, 3, 5)):
    train = pd.DataFrame([first, (8, 9)], index=["x", "y"])
    split = m4_global.Split("Demo", 2, 1, "D")
    events = _split(train, test, monkeypatch)
    table = m4_distributed.evaluate("workers", "demo", split, 2)
    return events, table


def test_holdout_scores_and_order(monkeypatch):
    events, table = _run(
        monkeypatch, pd.DataFrame([[7, 8], [8, 7]], index=["x", "y"])
    )
    variants = [(False, False), (True, False), (False, True), (True, True)]
    assert events == ["Demo-train", *variants, *reversed(variants), "Demo-test"]
    assert table.trial.tolist() == [0] * 4 + [1] * 4
    assert (table.mae == 2.5).all()
    assert (table.mase == 2).all()
    assert (table.misses == 2).all()
    assert (table.predictions == 4).all()
    assert (table.fit_seconds == 0.75).all()


@pytest.mark.parametrize(
    "index, values, first",
    [
        (["y", "x"], [[7, 6], [9, 8]], (1, 3, 5)),
        (["x", "y"], [[7], [8]], (1, 3, 5)),
        (["x", "y"], [[np.nan, 6], [9, 8]], (1, 3, 5)),
        (["x", "y"], [[7, 6], [9, 8]], (1, 1, 1)),
    ],
)
def test_invalid_holdout(monkeypatch, index, values, first):
    with pytest.raises(ValueError, match="test labels"):
        _run(monkeypatch, pd.DataFrame(values, index=index), first)
