# SPDX-License-Identifier: SUL-1.0
"""Checks predictions from tables with photos, documents and texts."""

import decimal
import io
import types
import warnings

import numpy as np
import pandas as pd
import pytest

from falak_ml import tables
from falak_ml.forecast import objects
from falak_ml.tables import _answers
from falak_ml.tables import _budget
from falak_ml.tables import _columns
from falak_ml.tables import _media_tables
from falak_ml.tables import _quick
from falak_ml.tables import _training
from tests import media_data

Image = pytest.importorskip("PIL.Image")


@pytest.fixture(name="shop", scope="module")
def _shop(tmp_path_factory):
    """Trains once on 120 photos."""
    folder = tmp_path_factory.mktemp("shop")
    frame = media_data.shop(folder)
    before = frame.copy(deep=True)
    model = media_data.fit(frame, "price", media_data.settings(folder))
    pd.testing.assert_frame_equal(frame, before)
    return folder, frame, model


def _role(model, name: str) -> pd.Series:
    return model.columns().set_index("name").loc[name]


def test_photos_lower_the_error_of_a_table(shop):
    """The whole color is constant, so only the vectors hold the answer."""
    folder, frame, model = shop
    plain = media_data.fit(
        frame,
        "price",
        media_data.settings(folder),
        roles={"photo": "ignored"},
    )
    assert _role(model, "photo")["role"] == "image"
    best = model.leaderboard()["rmse"].iat[0]
    assert best < 0.3 * plain.leaderboard()["rmse"].iat[0]
    assert (
        "photo (image): read by your own model, helps (RMSE 2" in model.report()
    )
    ranked = model.importance(frame, repeats=1)
    assert ranked["input"].iat[0] == "photo"


def test_new_photos_and_a_missing_one_get_predictions(shop):
    """Predictions follow unseen photos and survive a gap."""
    folder, _, model = shop
    for name, shade in (("dark.png", 0.05), ("light.png", 0.95)):
        (folder / name).write_bytes(media_data.png(shade, 999))
    new = pd.DataFrame(
        {"photo": ["dark.png", "light.png", "gone.png"], "size": 0.5}
    )
    with pytest.warns(UserWarning, match="gone.png in row 2 doesn't exist"):
        found = model.predict(new)
    assert found[0] < 35 and found[1] > 75 and np.isfinite(found[2])


def test_paths_bytes_and_pictures_give_the_same_predictions(shop):
    """A photo can be named, held as a file or held as pixels."""
    folder, frame, model = shop
    few = frame.head(6).drop(columns="price")
    expected = model.predict(few)
    contents = [(folder / name).read_bytes() for name in few["photo"]]
    pictures = [Image.open(io.BytesIO(content)) for content in contents]
    kinds = [
        [folder / name for name in few["photo"]],
        contents,
        pictures,
        [np.asarray(picture) for picture in pictures],
        [{"bytes": content, "path": None} for content in contents],
        [[content] for content in contents],
    ]
    for cells in kinds:
        column = pd.Series([None] * len(few), dtype=object)
        column[:] = cells
        found = model.predict(few.assign(photo=column))
        pd.testing.assert_series_equal(found, expected)


def test_saved_predictor_reads_photos_again(shop, tmp_path):
    """A reopened predictor gives the same numbers for the same files."""
    _, frame, model = shop
    model.save(tmp_path / "model.falak")
    again = tables.TablePredictor.load(tmp_path / "model.falak", trusted=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        found = again.predict(frame)
    pd.testing.assert_series_equal(found, model.predict(frame))


def test_predictors_of_other_versions_are_refused(shop, tmp_path):
    """Files from before photos were supported lack what they need."""
    _, frame, _ = shop
    settings = tables.MediaSettings(images=None, text=None)
    model = media_data.fit(frame[["size", "price"]], "price", settings)
    del vars(model._state)["reader"]  # pylint: disable=protected-access
    objects.save_object(model, tmp_path / "old.falak")
    with pytest.raises(ValueError, match="another version of Falak ML"):
        tables.TablePredictor.load(tmp_path / "old.falak", trusted=True)


def test_useless_photos_are_dropped_and_not_needed_again(tmp_path):
    """Noise leaves the model, while the other photo stays."""
    frame = media_data.shop(tmp_path)
    for index in range(len(frame)):
        content = media_data.png(0.5, 1000 + index)
        (tmp_path / f"back {index}.png").write_bytes(content)
    frame["back"] = [f"back {index}.png" for index in range(len(frame))]
    model = media_data.fit(frame, "price", media_data.settings(tmp_path))
    assert _role(model, "back")["role"] == "ignored"
    assert "didn't make predictions better" in _role(model, "back")["note"]
    assert _role(model, "photo")["role"] == "image"
    fewer = frame.drop(columns=["price", "back"])
    pd.testing.assert_series_equal(model.predict(fewer), model.predict(frame))


@pytest.mark.parametrize(
    "limit, errors, role",
    [
        (None, [1.0, 2.0], "text"),
        (None, [2.0, 1.0], "ignored"),
        (None, [0.0, 0.0], "ignored"),
        (60, [None], "text"),
        (60, [0.0, None], "text"),
    ],
)
def test_texts_stay_unless_there_is_time_to_show_that_they_are_useless(
    monkeypatch, limit, errors, role
):
    monkeypatch.setattr(
        _quick, "_lowest", lambda *args, **options: errors.pop(0)
    )
    rng = np.random.default_rng(0)
    texts = [" ".join(rng.choice(list("abcdefgh"), 6)) for _ in range(60)]
    frame = pd.DataFrame({"note": texts, "size": rng.normal(size=60)})
    model = media_data.fit(
        frame.assign(y=rng.normal(size=60)),
        "y",
        tables.MediaSettings(text=None),
        roles={"note": "text"},
        limit=limit,
    )
    assert _role(model, "note")["role"] == role
    assert not errors


@pytest.mark.parametrize("limit, role", [(60, "text"), (None, "ignored")])
def test_texts_stay_if_quick_models_run_out_of_time(limit, role):
    rows = np.arange(10)

    class Late(_training.Table):
        """Has only the scores of the average, with and without the text."""

        def compare(self, lineup, folds, jobs, budget):
            """Reports that the second model was left out."""
            found = {"average": np.zeros((10, 1))}
            late = {"linear": "skipped"}
            return _training.Results(rows, rows % 2, found, [], {}, late)

    table = Late(
        pd.DataFrame(index=rows),
        np.ones(10),
        _answers.Answers("regression", "rmse"),
        (_columns.Column("note", "text"), _columns.Column("size", "number")),
    )
    fold = types.SimpleNamespace(train=rows, test=rows)
    fold.without = lambda name: fold
    budget = _budget.Budget(limit)
    score = _quick.scorer(table, {"linear": 1}, 1, budget)
    kept, _, _ = _media_tables.useful(table, [fold], score, budget)
    assert kept.columns[0].role == role


def test_broken_and_missing_files_are_listed(tmp_path):
    """Two bad files become gaps and are named with a reason."""
    frame = media_data.shop(tmp_path)
    (tmp_path / "item 3.png").write_bytes(b"\x89PNG broken")
    (tmp_path / "item 5.png").unlink()
    with pytest.warns(UserWarning, match=r"count as missing \(2\): item 3"):
        model = media_data.fit(frame, "price", media_data.settings(tmp_path))
    unread = model.unread_files().set_index("file")
    assert dict(unread["problem"]) == {
        "item 3.png": "isn't a readable photo",
        "item 5.png": "doesn't exist",
    }
    assert unread["row"].tolist() == [3, 5]


def test_table_without_any_readable_file_says_why(tmp_path):
    """A wrong folder must not end in a model that guesses."""
    frame = pd.DataFrame(
        {"photo": [f"{index}.png" for index in range(30)], "y": range(30)}
    )
    with pytest.raises(ValueError, match="No input could be read: 0.png"):
        media_data.fit(frame, "y", media_data.settings(tmp_path))
    frame["size"] = np.tile([1.0, 2.0, 4.0], 10)
    with pytest.warns(UserWarning, match="count as missing"):
        model = media_data.fit(frame, "y", media_data.settings(tmp_path))
    assert _role(model, "photo")["note"] == "none of its files could be read"


def test_photos_predict_classes(tmp_path):
    """Chances add up to one and follow the photo."""
    frame = media_data.shop(tmp_path)
    kinds = pd.cut(frame.pop("price"), 3, labels=["low", "mid", "high"])
    frame["kind"] = kinds.astype(str)
    model = media_data.fit(frame, "kind", media_data.settings(tmp_path))
    assert model.leaderboard()["accuracy"].iat[0] > 0.8
    chances = model.predict_chances(frame.head(9))
    np.testing.assert_allclose(chances.sum(axis=1), 1)
    assert set(chances) == {"low", "mid", "high"}


def _folds_of(model) -> pd.Series:
    return model.held_out_predictions().set_index("row")["fold"].sort_index()


def _twins(folder, count: int) -> pd.DataFrame:
    """Saves every photo again, larger and under another name."""
    frame = media_data.shop(folder, count)
    for name in frame["photo"]:
        with Image.open(folder / name) as photo:
            large = photo.resize((48, 48), Image.Resampling.BICUBIC)
            large.save(folder / f"copy of {name}")
    twin = frame.assign(photo="copy of " + frame["photo"])
    return pd.concat([frame, twin], ignore_index=True)


def test_copies_and_groups_stay_on_one_side_of_each_test(tmp_path):
    """Rows linked by a photo or by the user's group share a fold."""
    both = _twins(tmp_path, 60)
    both["owner"] = [f"owner {row // 2}" for row in range(120)]
    media = media_data.settings(tmp_path)
    with pytest.warns(UserWarning, match="120 rows share a photo, document"):
        model = media_data.fit(both, "price", media, group="owner")
    folds = _folds_of(model).to_numpy()
    np.testing.assert_array_equal(folds[:60], folds[60:])
    np.testing.assert_array_equal(folds[::2], folds[1::2])
    free = media_data.settings(tmp_path, keep_copies_together=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = media_data.fit(both, "price", free)
    folds = _folds_of(model).to_numpy()
    assert (folds[:60] != folds[60:]).mean() > 0.4


def test_too_many_copies_are_only_mentioned(tmp_path):
    """One photo for all rows leaves nothing to keep apart."""
    frame = media_data.shop(tmp_path, 60)
    frame["photo"] = "item 1.png"
    frame.loc[:5, "photo"] = "item 2.png"
    with pytest.warns(UserWarning, match="too many to keep on one side"):
        model = media_data.fit(frame, "price", media_data.settings(tmp_path))
    assert _folds_of(model).nunique() == 3


def test_copies_of_a_rare_class_leave_enough_groups(tmp_path):
    """A class with two sets of copies limits the number of folds."""
    both = _twins(tmp_path, 40)
    both["kind"] = np.where(both.pop("price") > 60, "a", "b")
    rare = [0, 1, 40, 41]
    both.loc[rare, "kind"] = "rare"
    media = media_data.settings(tmp_path)
    with pytest.warns(UserWarning, match="kept on one side"):
        model = media_data.fit(both, "kind", media)
    folds = _folds_of(model)
    assert folds.nunique() == 2
    assert folds.loc[0] == folds.loc[40] != folds.loc[1]


def test_time_and_group_work_with_photos(tmp_path):
    """Tests use later rows, and gaps in groups are still refused."""
    frame = media_data.shop(tmp_path)
    frame["when"] = pd.date_range("2024-01-01", periods=len(frame))
    media = media_data.settings(tmp_path)
    model = media_data.fit(frame, "price", media, time="when")
    held = model.held_out_predictions()
    assert held.groupby("fold")["row"].min().is_monotonic_increasing
    assert model.leaderboard()["rmse"].iat[0] < 15
    frame["owner"] = ["one", None] * 60
    with pytest.raises(ValueError, match="group"):
        media_data.fit(frame, "price", media, group="owner")


def _essays(count: int) -> tuple[list[str], np.ndarray]:
    """Makes unrelated texts with unrelated answers."""
    rng = np.random.default_rng(0)
    words = np.array([f"word{index}" for index in range(300)])
    texts = [" ".join(rng.choice(words, 40)) for _ in range(count)]
    return texts, rng.normal(size=count)


def test_repeated_texts_dont_look_predictable():
    """Without a text model, copies are still found."""
    texts, answers = _essays(40)
    frame = pd.DataFrame(
        {"text": texts * 3, "size": 1.0 * (np.arange(120) % 7)}
    )
    frame["y"] = np.tile(answers, 3)
    with pytest.warns(UserWarning, match="120 rows share"):
        model = media_data.fit(frame, "y", tables.MediaSettings(text=None))
    assert model.leaderboard()["rmse"].iat[0] > 0.9 * np.std(answers)
    free = tables.MediaSettings(text=None, keep_copies_together=False)
    model = media_data.fit(frame, "y", free)
    assert model.leaderboard()["rmse"].iat[0] < 0.5 * np.std(answers)


def test_document_words_predict_a_class(tmp_path):
    """Files are found next to the CSV that names them."""
    rng = np.random.default_rng(5)
    rows = []
    for index in range(90):
        kind = ("contract", "recipe")[index % 2]
        filler = " ".join(rng.choice(list("abcdefghij"), 30))
        text = f"This {kind} number {index} is about {kind} matters {filler}"
        name = f"{index}.docx" if index % 3 else f"{index}.txt"
        content = media_data.docx(text) if index % 3 else text.encode()
        (tmp_path / name).write_bytes(content)
        if rng.uniform() < 0.1:  # Some answers don't follow the document.
            kind = "contract" if kind == "recipe" else "recipe"
        rows.append({"file": name, "noise": rng.normal(), "kind": kind})
    pd.DataFrame(rows).to_csv(tmp_path / "files.csv", index=False)
    model = media_data.fit(
        tmp_path / "files.csv",
        "kind",
        tables.MediaSettings(text=None, keep_copies_together=False),
    )
    assert _role(model, "file")["role"] == "document"
    assert model.leaderboard()["log_loss"].iat[0] < 0.5


def test_objects_that_are_not_files_keep_their_role():
    """Decimal amounts stay numbers."""
    rng = np.random.default_rng(0)
    amounts = [decimal.Decimal(int(value)) / 4 for value in range(3, 63)]
    frame = pd.DataFrame({"amount": rng.permutation(amounts)})
    frame["y"] = frame["amount"].astype(float) * 2
    frame["other"] = rng.normal(size=60)
    model = media_data.fit(frame, "y", tables.MediaSettings())
    assert _role(model, "amount")["role"] == "number"
