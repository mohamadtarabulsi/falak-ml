# SPDX-License-Identifier: SUL-1.0
"""Versioned non-executable journal for live point ensembles."""

# Access the managed predictor state without exposing mutable internals.
# pylint: disable=protected-access

import dataclasses
import json
from pathlib import Path
import tempfile
import zipfile

import numpy as np
import pandas as pd

from falak_ml.forecast import _limits
from falak_ml.forecast import _live_journal as journal
from falak_ml.forecast import _predictor_io
from falak_ml.forecast.predictor import Predictor

_JOURNAL_LIMIT = 64 << 20
_PREDICTOR = "predictor.falak"
_EVIDENCE = "journal.json"


def _record(event):
    values = None
    if event.issued is not None:
        values = event.issued["prediction"].to_list()
    return {
        "origin": event.origin.isoformat(),
        "counts": event.counts,
        "predictions": values,
        "refit": event.refit,
        "windows": event.windows,
    }


def save(path, predictor, options, events):
    """Atomically publish the bounded archive including pending forecasts."""
    path = Path(path)
    payload = json.dumps(
        {
            "version": "live-1",
            "models": list(predictor.model_names),
            "options": dataclasses.asdict(options),
            "events": [_record(event) for event in events],
        },
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")
    if len(payload) > _JOURNAL_LIMIT:
        raise _limits.TooLarge("Live journal exceeds 64 MiB")
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        nested = Path(folder) / _PREDICTOR
        predictor.save(nested, data_only=True)
        output = Path(folder) / "live"
        with zipfile.ZipFile(output, "w") as bundle:
            bundle.write(nested, arcname=_PREDICTOR)
            bundle.writestr(_EVIDENCE, payload)
        if output.stat().st_size > 1 << 30:
            raise ValueError("Live predictor archive exceeds 1 GiB")
        output.replace(path)


def _issue(event, names, grid, predictions):
    if (
        not isinstance(predictions, list)
        or len(predictions) != len(grid) * len(names)
        or not all(isinstance(value, float) for value in predictions)
    ):
        raise ValueError("Invalid live forecast matrix")
    matrix = np.array(predictions).reshape(len(names), len(grid))
    frames = {
        name: grid.assign(prediction=values, model=name)
        for name, values in zip(names[:-1], matrix[:-1])
    }
    issued, blend = event.issue(frames)
    if not np.array_equal(blend["prediction"].to_numpy(), matrix[-1]):
        raise ValueError("Issued ensemble disagrees with recorded votes")
    return issued


def _replay(data, predictor, options):
    if (
        set(data) != {"version", "models", "events", "options"}
        or data["version"] != "live-1"
        or data["models"] != list(predictor.model_names)
        or not isinstance(data["events"], list)
        or not data["events"]
    ):
        raise ValueError("Invalid live archive metadata")
    config = predictor._config
    state = predictor._state
    events = []
    initial = None
    for record in data["events"]:
        anchor = pd.Timestamp(record["origin"]).as_unit("ns")
        if anchor.tzinfo is not None or anchor > predictor.origin:
            raise ValueError("Invalid live origin")
        grid = journal.grid(state.history, anchor, config)
        if events:
            event = journal.advance(
                events,
                state.history,
                anchor,
                options,
                config.objective,
                initial,
                journal.favorite(state),
            )
        else:
            initial = journal.seed(state, anchor, options, config)
            event = journal.Event(anchor, state.counts)
        if record["predictions"] is not None:
            event = _issue(
                event, predictor.model_names, grid, record["predictions"]
            )
        if json.dumps(_record(event), sort_keys=True) != json.dumps(
            record, sort_keys=True
        ):
            raise ValueError("Inconsistent live decision history")
        events.append(event)
    if events[-1].origin != predictor.origin:
        raise ValueError("Missing latest live origin")
    return events


def load(path, checkpoints):
    """Restore a predictor, then check each decision at its original cutoff."""
    with _predictor_io.checked(), _predictor_io.open_bundle(path) as bundle:
        if (
            sorted(bundle.namelist()) != [_EVIDENCE, _PREDICTOR]
            or bundle.getinfo(_EVIDENCE).file_size > _JOURNAL_LIMIT
            or any(
                entry.compress_type != zipfile.ZIP_STORED
                or entry.file_size != entry.compress_size
                or entry.flag_bits & 1
                for entry in bundle.infolist()
            )
        ):
            raise ValueError("Unexpected live archive contents")
        data = json.loads(bundle.read(_EVIDENCE))
        options = journal.Options(**data["options"])
        with tempfile.TemporaryDirectory() as folder:
            nested = Path(folder) / _PREDICTOR
            nested.write_bytes(bundle.read(_PREDICTOR))
            predictor = Predictor.load(nested, checkpoints=checkpoints)
        events = _replay(data, predictor, options)
        return predictor, data["options"], events
