# SPDX-License-Identifier: SUL-1.0
"""The list of tables is complete, or says what it leaves out."""

import os

import pytest

from falak_ml.assistant import _listing


def _listed(*folders):
    """Returns the path below the first folder and the kind of each row."""
    found = _listing.files([str(folder) for folder in folders])
    rows = found["from_file"]["files"]["rows"]
    return [(os.path.relpath(row[0], folders[0]), row[1]) for row in rows]


def _write(folder, *names):
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        (folder / name).write_text("a\n1\n")


def test_a_table_is_listed_however_deep_it_lies(tmp_path):
    place = tmp_path.joinpath("Company", "2026", "Q1", "North", "Shop", "Till")
    _write(place, "sales.csv")
    assert _listed(tmp_path) == [
        (os.path.join("Company/2026/Q1/North/Shop/Till", "sales.csv"), "table")
    ]
    assert "next" not in _listing.files([str(tmp_path)])


def test_photos_and_other_folders_leave_room_for_every_table(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(_listing, "_MOST_SEEN", 5)
    _write(tmp_path / "a", *(f"{i:03}.jpg" for i in range(50)), "sales.csv")
    _write(tmp_path / "b", "stock.csv")
    folders = tmp_path / "a", tmp_path / "b"
    assert dict(_listed(*folders)) == {
        "sales.csv": "table",
        os.path.join("..", "b", "stock.csv"): "table",
    }
    _write(tmp_path / "a", *(f"{i}.csv" for i in range(10)))
    found = _listing.files(list(map(str, folders)))
    assert "stopped after 5" in found["next"]
    assert str(tmp_path / "b" / "stock.csv") in str(found["from_file"])


def test_settings_of_programs_do_not_push_tables_off_the_list(tmp_path):
    _write(tmp_path, "sales.csv")
    os.utime(tmp_path / "sales.csv", (1e9, 1e9))
    _write(tmp_path / "modules", *(f"{i}.json" for i in range(100)))
    assert _listed(tmp_path)[0] == ("sales.csv", "table")


def test_the_mark_of_an_open_workbook_is_not_a_table(tmp_path):
    # Excel keeps such a file beside a workbook as long as it is open.
    _write(tmp_path, "sales.xlsx", "~$sales.xlsx", "~backup.csv")
    names = {name for name, _ in _listed(tmp_path)}
    assert names == {"sales.xlsx", "~backup.csv"}


def test_folders_inside_each_other_list_a_table_once(tmp_path):
    _write(tmp_path / "sales", "s.csv")
    _write(tmp_path / ".data", "x.csv")
    folders = tmp_path, tmp_path / "sales", tmp_path / ".data"
    names = [os.path.join("sales", "s.csv"), os.path.join(".data", "x.csv")]
    assert sorted(name for name, _ in _listed(*folders)) == sorted(names)


@pytest.mark.skipif(os.name == "nt", reason="links need rights on Windows")
def test_a_link_that_leads_in_a_circle_is_not_followed(tmp_path):
    _write(tmp_path / "a", "s.csv")
    (tmp_path / "a" / "again").symlink_to(tmp_path)
    assert _listed(tmp_path) == [(os.path.join("a", "s.csv"), "table")]
