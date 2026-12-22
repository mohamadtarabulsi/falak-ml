# SPDX-License-Identifier: SUL-1.0
"""Checks pretrained models without downloading any."""

# pylint: disable=protected-access

import io
import json
import sys
import types

import numpy as np
import pandas as pd
import pytest

from falak_ml import tables
from falak_ml.tables import _media_embed
from falak_ml.tables import _media_read
from falak_ml.tables import media_settings
from tests import media_data


class _Counted:
    """Stands in for a pretrained model and counts what it reads."""

    batch = 32
    read = 0

    def __init__(self, model, device):
        del device
        self.key = f"{model.repository}@{model.revision}"

    def prepare(self, item):
        """Passes the photo on."""
        return item

    def run(self, items):
        """Returns the brightness of each half."""
        _Counted.read += len(items)
        return media_data.halves(items).astype(np.float32)


@pytest.fixture(name="counted")
def _counted(monkeypatch, tmp_path):
    """Replaces the library and the download of image models."""
    pytest.importorskip("PIL.Image")
    monkeypatch.setitem(_media_embed._KINDS, "timm", _Counted)
    monkeypatch.setattr(_media_embed, "installed", lambda model: True)
    monkeypatch.setattr(_media_embed, "_library", lambda model: None)
    monkeypatch.setattr(
        _media_embed, "_download", lambda model: tmp_path / "commit1"
    )
    monkeypatch.setattr(_Counted, "read", 0)
    _media_embed._started.cache_clear()
    yield _Counted
    _media_embed._started.cache_clear()


def _reader(folder, **options) -> _media_read.Reader:
    settings = tables.MediaSettings(folder=folder, **options)
    return _media_read.Reader(settings, {"photo": "image"})


def test_each_photo_is_read_once(counted, tmp_path):
    """Names, copies and second runs don't cost anything."""
    for name in ("a.png", "same as a.png"):
        (tmp_path / name).write_bytes(media_data.png(0.2, 1))
    (tmp_path / "b.png").write_bytes(media_data.png(0.7, 2))
    names = ["a.png", "b.png", "same as a.png", "a.png"] * 3
    frame = pd.DataFrame({"photo": names})
    cache = tmp_path / "cache"
    first, _ = _reader(tmp_path, cache=cache).read(frame)
    assert counted.read == 2
    again, _ = _reader(tmp_path, cache=cache).read(frame)
    assert counted.read == 2
    for old, new in zip(first["photo"], again["photo"]):
        np.testing.assert_array_equal(old.vector, new.vector)
    (tmp_path / "a.png").write_bytes(media_data.png(0.9, 3))
    _reader(tmp_path, cache=cache).read(frame)
    assert counted.read == 3
    _reader(tmp_path, cache=cache, images="mobilenet-small").read(frame)
    assert counted.read == 6


def test_saved_predictor_names_its_model(counted, tmp_path):
    """The file holds the name and the commit, not the weights."""
    frame = media_data.shop(tmp_path)
    settings = tables.MediaSettings(images="owner/model", folder=tmp_path)
    model = media_data.fit(frame, "price", settings)
    assert counted.read == len(frame)
    model.save(tmp_path / "model.falak")
    content = (tmp_path / "model.falak").read_bytes()
    assert b"owner/model" in content and b"commit1" in content
    assert b"_Counted" not in content
    again = tables.TablePredictor.load(tmp_path / "model.falak", trusted=True)
    pd.testing.assert_series_equal(again.predict(frame), model.predict(frame))
    note = model.columns().set_index("name").loc["photo", "note"]
    assert note.startswith("read by owner/model, helps")


def _without(monkeypatch, *names: str) -> None:
    """Pretends that libraries aren't installed."""
    find = _media_embed.importlib.util.find_spec
    monkeypatch.setattr(
        _media_embed.importlib.util,
        "find_spec",
        lambda name, *rest: None if name in names else find(name, *rest),
    )
    for name in names:
        monkeypatch.setitem(sys.modules, name, None)


def test_missing_extras_are_named(monkeypatch, tmp_path):
    """The default is left out with a note, a chosen model is an error."""
    pytest.importorskip("PIL.Image")
    _without(monkeypatch, "timm", "model2vec")
    frame = media_data.shop(tmp_path, 60)
    model = media_data.fit(
        frame, "price", tables.MediaSettings(folder=tmp_path)
    )
    assert model.leaderboard()["rmse"].notna().all()
    reader = _reader(tmp_path)
    assert "pip install 'falak-ml[images]'" in reader.notes["images"]
    assert reader.model_name("image") is None
    cells, _ = reader.read(frame)
    assert cells["photo"].iat[0].looks is not None
    with pytest.raises(ImportError, match=r"needs: .*falak-ml\[images\]"):
        _reader(tmp_path, images="dinov2-small")
    with pytest.raises(ImportError, match=r"falak-ml\[documents\]"):
        _media_read.Reader(
            tables.MediaSettings(text="potion-multilingual"), {"a": "text"}
        )


def _hub(monkeypatch, answer) -> list:
    """Replaces the Hugging Face client and records what is asked for."""
    asked = []

    def snapshot_download(repository, **options):
        asked.append((repository, options))
        if isinstance(answer, Exception):
            raise answer
        return str(answer)

    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        types.SimpleNamespace(snapshot_download=snapshot_download),
    )
    monkeypatch.setattr(_media_embed, "_library", lambda model: None)
    monkeypatch.setattr(_media_embed, "installed", lambda model: True)
    _media_embed._download.cache_clear()
    return asked


def test_a_lost_network_only_stops_a_chosen_model(monkeypatch):
    """The default falls back to words with a note."""
    _hub(monkeypatch, OSError("no route"))
    reader = _media_read.Reader(tables.MediaSettings(), {"note": "text"})
    assert "Couldn't download potion-small" in reader.notes["text"]
    cells, _ = reader.read(pd.DataFrame({"note": ["some words", None]}))
    assert cells["note"].iat[0].words == "some words"
    settings = tables.MediaSettings(text="bge-small")
    with pytest.raises(ValueError, match="Couldn't download bge-small.*route"):
        _media_read.Reader(settings, {"note": "text"})


def test_downloads_are_fixed_and_safe(monkeypatch, tmp_path):
    """Only safetensors weights of one commit are used."""
    folder = tmp_path / "0123abc"
    folder.mkdir()
    (folder / "pytorch_model.bin").write_bytes(b"")
    asked = _hub(monkeypatch, folder)
    named = media_settings.find("owner/model@v2", "text")
    with pytest.raises(ValueError, match="no safetensors weights"):
        _media_embed.pinned(named)
    (folder / "model.safetensors").write_bytes(b"")
    assert _media_embed.pinned(named).revision == "0123abc"
    repository, options = asked[-1]
    assert (repository, options["revision"]) == ("owner/model", "v2")
    assert not any(
        pattern.endswith((".bin", ".py", ".pt"))
        for pattern in options["allow_patterns"]
    )
    _media_embed._download.cache_clear()


def test_your_own_text_model_is_used_and_checked():
    """A function gets passages and must return one row for each."""

    def lengths(texts):
        assert all(isinstance(text, str) for text in texts)
        return np.array([[len(text), 1.0] for text in texts])

    texts = ["one two", "one  two three", None]
    reader = _media_read.Reader(
        tables.MediaSettings(text=lengths), {"note": "text"}
    )
    cells, _ = reader.read(pd.DataFrame({"note": texts}))
    found = [cell.vector for cell in cells["note"]]
    assert [vector[0] for vector in found[:2]] == [7, 13]
    assert found[2] is None
    assert reader.model_name("text") == "your own model"
    wrong = _media_read.Reader(
        tables.MediaSettings(text=lambda texts: np.ones(3)), {"note": "text"}
    )
    with pytest.raises(ValueError, match=r"shape \(3,\) for 2 inputs"):
        wrong.read(pd.DataFrame({"note": texts}))


def test_models_are_listed_with_open_licenses():
    """Every listed model may be used commercially."""
    listed = tables.media_models()
    assert set(listed["license"]) <= {"MIT", "Apache-2.0", "BSD-3-Clause"}
    assert listed.groupby("reads")["default"].sum().eq(1).all()
    assert listed["seconds"].gt(0).all() and listed["name"].is_unique
    with pytest.raises(ValueError, match="Unknown model"):
        tables.MediaSettings(images="nothing")
    with pytest.raises(ValueError, match="Unknown model"):
        tables.MediaSettings(images="bge-small")
    with pytest.raises(ValueError, match="at least one passage"):
        tables.MediaSettings(most_passages=0)


@pytest.fixture(name="local")
def _local(monkeypatch, tmp_path):
    """Loads models from a folder instead of the Hub."""
    folder = tmp_path / "local"
    folder.mkdir()
    monkeypatch.setattr(_media_embed, "_download", lambda model: folder)
    _media_embed._started.cache_clear()
    yield folder
    _media_embed._started.cache_clear()


def _tokenizer(words: list[str]):
    tokenizers = pytest.importorskip("tokenizers")
    numbered = {word: index for index, word in enumerate(words)}
    made = tokenizers.Tokenizer(
        tokenizers.models.WordLevel(numbered, unk_token="[UNK]")
    )
    made.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    return made


def test_word_vectors_are_averaged(local):
    """A small model2vec model gives the mean of its word vectors."""
    library = pytest.importorskip("model2vec")
    words = ["[UNK]", "[PAD]", "red", "blue", "green"]
    vectors = np.random.default_rng(0).normal(size=(5, 4)).astype(np.float32)
    library.StaticModel(
        vectors, _tokenizer(words), normalize=False
    ).save_pretrained(str(local))
    text = "red " * 300 + "blue " * 240  # Two passages of 1,200 letters.
    reader = _media_read.Reader(tables.MediaSettings(), {"note": "text"})
    cells, _ = reader.read(pd.DataFrame({"note": ["red blue blue", text]}))
    np.testing.assert_allclose(
        cells["note"].iat[0].vector,
        (vectors[2] + 2 * vectors[3]) / 3,
        atol=1e-5,
    )
    middle = (vectors[2] + vectors[3]) / 2
    assert np.abs(cells["note"].iat[1].vector - middle).max() < 0.02


def test_timm_models_get_scaled_photos(local):
    """The vector equals timm's own preparation and forward pass."""
    timm = pytest.importorskip("timm")
    torch = pytest.importorskip("torch")
    image = pytest.importorskip("PIL.Image")
    torch.manual_seed(0)
    model = timm.create_model(
        "test_vit.r160_in1k", pretrained=False, num_classes=7
    )
    timm.models.save_for_hf(model, local, safe_serialization=True)
    pixels = np.random.default_rng(1).integers(0, 255, (90, 120, 3))
    photo = image.fromarray(pixels.astype(np.uint8))
    stream = io.BytesIO()
    photo.save(stream, format="PNG")
    settings = tables.MediaSettings(images="timm/test", device="cpu")
    reader = _media_read.Reader(settings, {"photo": "image"})
    cells, _ = reader.read(pd.DataFrame({"photo": [stream.getvalue()]}))
    model.reset_classifier(0)
    model.eval()
    shape = timm.data.resolve_model_data_config(model)
    ready = timm.data.create_transform(**shape, is_training=False)(photo)
    with torch.inference_mode():
        expected = model(ready.unsqueeze(0))[0].numpy()
    found = cells["photo"].iat[0].vector
    # Some processors compute with 16-bit numbers.
    assert np.linalg.norm(found - expected) < 0.05 * np.linalg.norm(expected)


def test_sentence_models_read_every_passage(local):
    """The vector is the mean over passages, each with the prompt."""
    library = pytest.importorskip("sentence_transformers")
    transformers = pytest.importorskip("transformers")
    torch = pytest.importorskip("torch")
    words = ["[UNK]", "[PAD]", "[CLS]", "[SEP]", "[MASK]", "query", ":"]
    words += [f"w{index}" for index in range(50)]
    torch.manual_seed(0)
    config = transformers.BertConfig(
        vocab_size=len(words),
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=16,
        max_position_embeddings=512,
    )
    inner = local.parent / "inner"
    transformers.BertModel(config).save_pretrained(inner)
    transformers.PreTrainedTokenizerFast(
        tokenizer_object=_tokenizer(words),
        unk_token="[UNK]",
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        mask_token="[MASK]",
        model_max_length=512,
    ).save_pretrained(inner)
    library.SentenceTransformer(str(inner), device="cpu").save(str(local))
    assert json.loads((local / "config.json").read_text())["hidden_size"] == 16
    rng = np.random.default_rng(0)
    text = " ".join(rng.choice(words[7:], 700))
    settings = tables.MediaSettings(text="e5-multilingual", device="cpu")
    reader = _media_read.Reader(settings, {"note": "text"})
    cells, _ = reader.read(pd.DataFrame({"note": [text, "w1 w2"]}))
    direct = library.SentenceTransformer(str(local), device="cpu")
    parts = _media_read._media_texts.passages(text, 16)
    assert len(parts) == 3
    for cell, passages in zip(cells["note"], (parts, ["w1 w2"])):
        inputs = ["query: " + part for part in passages]
        expected = direct.encode(inputs).mean(axis=0)
        gap = np.linalg.norm(cell.vector - expected)
        assert gap < 0.05 * np.linalg.norm(expected)
