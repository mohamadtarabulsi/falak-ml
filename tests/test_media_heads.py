# SPDX-License-Identifier: SUL-1.0
"""Checks predictions from words and vectors, and the search for copies."""

# pylint: disable=protected-access

import io

import numpy as np
import pandas as pd
import pytest
from sklearn import decomposition
from sklearn import linear_model
from sklearn import pipeline
from sklearn.feature_extraction import text as text_features

from falak_ml.tables import _answers
from falak_ml.tables import _columns
from falak_ml.tables import _encoding
from falak_ml.tables import _media_cells
from falak_ml.tables import _media_copies
from falak_ml.tables import _media_heads
from falak_ml.tables import _media_photos
from falak_ml.tables import _training


def _related(first: np.ndarray, second: np.ndarray) -> float:
    return np.corrcoef(first.ravel(), second.ravel())[0, 1]


def test_noise_looks_useless_on_its_own_training_rows():
    """150 random numbers fit 200 random answers, but not honestly."""
    rng = np.random.default_rng(0)
    vectors, answers = rng.normal(size=(200, 150)), rng.normal(size=(200, 1))
    found = _media_heads.VectorHead().learn(vectors, answers, None)
    assert found.shape == (200, 2)
    assert abs(_related(found[:, :1], answers)) < 0.25
    words = [f"word{index}" for index in range(100)]
    texts = [" ".join(rng.choice(words, 20)) for _ in range(200)]
    head = _media_heads.WordHead()
    assert _related(head.learn(texts, answers, None), answers) < 0.25


def test_straight_and_curved_relations_are_found():
    """The second column follows a relation that the first can't."""
    rng = np.random.default_rng(1)
    vectors = rng.normal(size=(500, 5))
    straight, curved = vectors[:, :1] * 3, vectors[:, :1] ** 2 * 2
    head = _media_heads.VectorHead()
    found = head.learn(vectors, np.hstack([straight, curved]), None)
    assert _related(found[:, 0], straight) > 0.99
    assert abs(_related(found[:, 1], curved)) < 0.3
    assert _related(found[:, 3], curved) > 0.8
    new = rng.normal(size=(100, 5))
    assert _related(head.predict(new)[:, 3], new[:, 0] ** 2) > 0.8


def test_groups_are_not_recognized():
    """Rows of a group look alike, but their shared answer is random."""
    rng = np.random.default_rng(2)
    groups = np.repeat(np.arange(40), 5)
    vectors = rng.normal(size=(40, 60))[groups]
    vectors += rng.normal(0, 0.01, vectors.shape)
    answers = rng.normal(size=(40, 1))[groups]
    apart = _media_heads.VectorHead().learn(vectors, answers, groups)
    mixed = _media_heads.VectorHead().learn(vectors, answers, None)
    assert abs(_related(apart[:, 1], answers)) < 0.35
    assert _related(mixed[:, 1], answers) > 0.8
    # One customer with most rows leaves few for the smallest training part.
    large = np.where(np.arange(200) < 150, 0, groups)
    found = _media_heads.VectorHead().learn(vectors, answers, large)
    assert np.isfinite(found).all()


def test_rows_without_a_vector_stay_missing():
    """Gaps are left to the table models."""
    rng = np.random.default_rng(3)
    vectors = rng.normal(size=(50, 4))
    vectors[::5] = np.nan
    head = _media_heads.VectorHead()
    found = head.learn(vectors, rng.normal(size=(50, 1)), None)
    np.testing.assert_array_equal(
        np.isnan(found).all(axis=1), np.arange(50) % 5 == 0
    )
    assert np.isnan(head.predict(vectors[:1])).tolist() == [[True, True]]
    assert head.gaps(3).shape == (3, 2)
    few = _media_heads.VectorHead()
    assert few.learn(vectors[:9], np.ones((9, 1)), None).shape == (9, 0)


def test_large_tables_learn_from_whole_groups(monkeypatch):
    """Only some groups are used, and every row gets a prediction."""
    monkeypatch.setattr(_media_heads, "_MOST", 100)
    groups = np.random.default_rng(4).permutation(np.repeat(np.arange(80), 5))
    chosen = _media_heads._sample(400, groups)
    counts = np.bincount(groups[chosen])
    assert set(counts) == {0, 5} and 100 <= len(chosen) <= 105
    assert len(_media_heads._sample(400, None)) == 100
    rng = np.random.default_rng(5)
    vectors = rng.normal(size=(400, 3))
    found = _media_heads.VectorHead().learn(vectors, vectors[:, :1], groups)
    assert _related(found[:, 0], vectors[:, 0]) > 0.99


def test_word_weights_equal_the_whole_pipeline():
    """Collapsing topics and weights into one table changes nothing."""
    rng = np.random.default_rng(6)
    words = np.array([f"w{index}" for index in range(400)])
    texts = [" ".join(rng.choice(words, 30)) for _ in range(300)]
    good = np.array([[text.split().count("w7")] for text in texts])
    answers = np.hstack([good * 5.0, rng.normal(size=(300, 1))])
    head = _media_heads.WordHead()
    honest = head.learn(texts, answers, None)
    assert _related(honest[:, 0], answers[:, 0]) > 0.5
    whole = pipeline.make_pipeline(
        text_features.TfidfVectorizer(
            min_df=3, max_features=20_000, sublinear_tf=True
        ),
        decomposition.TruncatedSVD(200, random_state=0),
        linear_model.RidgeCV(np.logspace(-2, 4, 13)),
    ).fit(texts, answers)
    new = [" ".join(rng.choice(words, 30)) for _ in range(20)] + [""]
    np.testing.assert_allclose(head.predict(new), whole.predict(new), atol=1e-4)


def test_words_of_scripts_without_spaces_are_learned():
    """One Chinese character decides the answer."""
    rng = np.random.default_rng(7)
    marks = [chr(code) for code in range(0x4E00, 0x4E80)]
    answers = np.arange(200) % 2
    texts = [
        "".join(rng.permutation([*rng.choice(marks, 15), "\u597d" * answer]))
        for answer in answers
    ]
    found = _media_heads.WordHead().learn(texts, answers.reshape(-1, 1), None)
    assert _related(found, answers) > 0.8


def test_new_rows_never_change_what_was_learned():
    """The encoder gives a row the same inputs alone or among others."""
    rng = np.random.default_rng(8)
    words = np.array([f"w{index}" for index in range(50)])
    frame = pd.DataFrame(
        {"note": [" ".join(rng.choice(words, 12)) for _ in range(80)]}
    )
    encoder = _encoding.Encoder((_columns.Column("note", "text"),))
    learned = encoder.learn(frame, rng.normal(size=(80, 1)))
    assert list(learned) == ["note words", "note prediction 1"]
    alone = encoder.transform(frame.iloc[[7]])
    together = encoder.transform(frame).iloc[[7]].reset_index(drop=True)
    pd.testing.assert_frame_equal(alone, together)
    # The honest prediction comes from a model that hasn't seen the row.
    assert abs(alone.iat[0, 1] - learned.iat[7, 1]) > 1e-6
    assert encoder.without("note").columns == ()


def test_answers_of_test_rows_never_reach_the_inputs():
    """Changing them must not change a single number of their fold."""
    rng = np.random.default_rng(10)
    words = np.array([f"w{index}" for index in range(40)])
    cells = [
        _media_cells.Cell(" ".join(rng.choice(words, 12)), vector=vector)
        for vector in rng.normal(size=(60, 8))
    ]
    train, test = np.arange(40), np.arange(40, 60)
    answers = _answers.Answers.prepare(
        pd.Series(rng.normal(size=60)), "regression", "rmse"
    )
    folds = []
    for shift in (0, 100):
        target = np.linspace(0, 1, 60)
        target[test] += shift
        table = _training.Table(
            _table(note=cells),
            target,
            answers,
            (_columns.Column("note", "text"),),
        )
        folds += table.encode([(train, test)], 1)
    assert folds[0].inputs.shape == (40, 4)
    pd.testing.assert_frame_equal(folds[0].inputs, folds[1].inputs)
    pd.testing.assert_frame_equal(folds[0].held, folds[1].held)


def _numbered(links, count: int) -> np.ndarray:
    """Merges linked rows one pair at a time."""
    found = np.arange(count)
    for left, right in links:
        found[found == found[right]] = found[left]
    return np.unique(found, return_inverse=True)[1]


def test_copy_search_equals_a_comparison_of_every_pair(monkeypatch):
    """Blocks connect the same rows, also through a third one."""
    monkeypatch.setattr(_media_copies, "_BLOCK", 7)
    rng = np.random.default_rng(9)
    base = rng.normal(size=(30, 8))[rng.integers(0, 30, 100)]
    vectors = base + rng.normal(0, 0.12, base.shape)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    links = np.concatenate(_media_copies._alike(vectors, np.arange(100), 0.95))
    every = np.argwhere(vectors @ vectors.T >= 0.95)
    expected = _numbered(every, 100)
    assert 10 < expected.max() < 90
    found = _numbered(links, 100)
    np.testing.assert_array_equal(
        found[:, None] == found, expected[:, None] == expected
    )
    # Turned by 0, 30, 15, 45 and 90 degrees: neighbors are 15 degrees apart.
    angles = np.radians([0, 30, 15, 45, 90])
    chain = np.column_stack([np.cos(angles), np.sin(angles)])
    monkeypatch.setattr(_media_copies, "_BLOCK", 2)
    links = np.concatenate(_media_copies._alike(chain, np.arange(5), 0.95))
    assert _same(_numbered(links, 5)) == {(0, 1, 2, 3)}


def _table(**columns) -> pd.DataFrame:
    """Puts prepared cells in a table."""
    made = {}
    for name, cells in columns.items():
        made[name] = pd.Series([None] * len(cells), dtype=object)
        made[name][:] = cells
    return pd.DataFrame(made)


def _same(found: np.ndarray) -> set[tuple[int, ...]]:
    """Lists sets of at least two linked rows."""
    sets = [np.flatnonzero(found == mark) for mark in np.unique(found)]
    return {tuple(map(int, rows)) for rows in sets if len(rows) > 1}


def test_edited_texts_are_copies_and_other_texts_are_not():
    """One changed word in sixty still counts as the same text."""
    rng = np.random.default_rng(0)
    words = [f"w{index}" for index in range(400)]
    first, other = " ".join(rng.choice(words, 60)), " ".join(words[:60])
    texts = [first, other, first.replace(first.split()[30], "new")]
    # Short answers such as "short" repeat by chance.
    texts += ["short", "short", None]
    cells = [
        _media_cells.Cell(words=text, prints=(text,) if text else ())
        for text in texts
    ]
    assert _same(_media_copies.groups(_table(text=cells))) == {(0, 2)}
    owners = pd.Series(["a", "b", "c", "b", "d", "e"])
    linked = _media_copies.groups(_table(text=cells), owners)
    assert _same(linked) == {(0, 2), (1, 3)}
    assert _media_copies.groups(_table(text=cells[3:])) is None


@pytest.mark.parametrize("bench", [False, True])
def test_same_photos_are_copies_and_same_backgrounds_are_not(bench):
    """Products on white or on one striped bench differ from each other."""
    image = pytest.importorskip("PIL.Image")
    draw = pytest.importorskip("PIL.ImageDraw")
    rng = np.random.default_rng(1)
    photos = []
    for _ in range(40):
        photo = image.new("RGB", (200, 200), "white")
        for left in range(0, 200, 40) if bench else ():
            draw.Draw(photo).rectangle((left, 0, left + 20, 200), "black")
        corners = [tuple(map(int, rng.integers(40, 160, 2))) for _ in range(4)]
        draw.Draw(photo).polygon(corners, fill=(140, 140, 140))
        photos.append(photo)
    stream = io.BytesIO()
    photos[3].save(stream, format="JPEG", quality=40)
    photos.append(image.open(stream))
    photos.append(photos[5].resize((70, 70)))
    photos.append(photos[7].point(lambda value: value * 9 // 10 + 10))
    cells = [
        _media_cells.Cell(
            prints=(str(number),), outlines=(_media_photos.outline(photo),)
        )
        for number, photo in enumerate(photos)
    ]
    found = _same(_media_copies.groups(_table(photo=cells)))
    assert found == {(3, 40), (5, 41), (7, 42)}


def test_equal_files_are_found_in_tables_of_any_size(monkeypatch):
    """Above the limit only near copies are skipped."""
    monkeypatch.setattr(_media_copies, "_MOST", 3)
    outline = np.ones(4) / 2
    cells = [
        _media_cells.Cell(prints=(mark,), outlines=(outline,))
        for mark in "abcdb"
    ]
    assert _same(_media_copies.groups(_table(photo=cells))) == {(1, 4)}
