# SPDX-License-Identifier: SUL-1.0
"""Settings files of automatic and advanced runs."""

import dataclasses
import json

import pytest

from falak_ml.forecast import Settings
from falak_ml.forecast import settings as module

_VALUES = {
    "horizon": 7,
    "date": "day",
    "target": "units",
    "series": ["store"],
    "freq": "D",
    "combine": None,
    "empty": None,
    "stock": None,
    "fix": [],
    "known": [],
    "past": [],
    "static": [],
    "categorical": [],
    "flags": {"color": ["red"]},
    "max_gap": 0,
    "cut_gaps": True,
    "keep_ended": False,
    "skip_closed": True,
    "min_history": 0,
    "metric": "mae",
    "season": 7,
    "preset": None,
    "models": ["seasonal"],
    "weights": {},
    "windows": 2,
    "calibration_windows": 1,
    "level": 0.8,
    "lowest": 0,
    "time_limit": None,
    "trust": "none",
}


def test_file_restores_the_settings(tmp_path):
    settings = Settings(**_VALUES)
    settings.save(tmp_path / "settings.json")
    assert Settings.load(tmp_path / "settings.json") == settings


def test_save_never_replaces_a_file(tmp_path):
    settings = Settings(**_VALUES)
    settings.save(tmp_path / "settings.json")
    with pytest.raises(FileExistsError):
        settings.save(tmp_path / "settings.json")


def test_missing_settings_are_explained():
    values = {k: value for k, value in _VALUES.items() if k != "level"}
    with pytest.raises(ValueError, match="level: Share of outcomes"):
        module.read(values)


def test_unknown_settings_are_refused():
    with pytest.raises(ValueError, match=r"Unknown settings \['levle'\]"):
        module.read({**_VALUES, "levle": 0.9})


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("horizon", 7.5),
        ("horizon", True),
        ("series", "store"),
        ("known", [1]),
        ("flags", {"color": "red"}),
        ("weights", {"ridge": "half"}),
        ("level", "high"),
    ],
)
def test_wrong_types_name_the_setting(name, value):
    with pytest.raises(ValueError, match=f"{name} cannot be"):
        Settings(**{**_VALUES, name: value})


def test_other_versions_are_refused(tmp_path):
    body = {"version": 2, **_VALUES}
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(body), encoding="utf-8")
    with pytest.raises(ValueError, match="version 1"):
        Settings.load(path)


def test_every_setting_has_a_sentence():
    for field in dataclasses.fields(Settings):
        assert field.metadata["help"]
