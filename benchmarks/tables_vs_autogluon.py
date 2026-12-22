# SPDX-License-Identifier: SUL-1.0
"""Compares TablePredictor with AutoGluon Tabular on public tables.

Each tool needs its own environment, as they accept different versions of
scikit-learn. Every case runs in a fresh process with the same rows, cores and
time limit.
"""

import argparse
import importlib
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import time
import typing

import numpy as np
import pandas as pd
import public_tables

_METRICS = {
    "binary": "log_loss",
    "multiclass": "log_loss",
    "regression": "root_mean_squared_error",
}


class Case(typing.NamedTuple):
    """One table, split and time limit for one tool and preset."""

    tool: str
    preset: str
    seconds: int
    table: str
    repeat: int
    cores: tuple[int, ...]

    @property
    def key(self) -> str:
        """Names the case in result files."""
        return "-".join(map(str, self[:5]))


def _task(source: public_tables.Source, target: pd.Series) -> str:
    if source.kind == "number":
        return "regression"
    return "binary" if target.nunique() == 2 else "multiclass"


def _loss(task: str, actual: pd.Series, found) -> float:
    """Scores both tools with the same formula."""
    if task == "regression":
        return float(np.sqrt(np.mean((actual - np.asarray(found)) ** 2)))
    places = found.columns.get_indexer(actual)
    chances = found.to_numpy(dtype=float)
    chances = chances / chances.sum(axis=1, keepdims=True)
    chosen = chances[np.arange(len(actual)), places]
    return float(-np.log(np.clip(chosen, 1e-15, None)).mean())


def _guess(task: str, train: pd.Series, test: pd.Series) -> float:
    """Scores the class shares or the mean of the training rows."""
    if task == "regression":
        return _loss(task, test, np.full(len(test), train.mean()))
    shares = train.value_counts(normalize=True)
    row = pd.DataFrame([shares.to_numpy()] * len(test), columns=shares.index)
    return _loss(task, test, row)


def _size(folder: pathlib.Path) -> int:
    return sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())


def _predict(model, task: str, inputs: pd.DataFrame, chances: str):
    """Times the predictions for all test rows."""
    began = time.perf_counter()
    if task == "regression":
        found = model.predict(inputs)
    else:
        found = getattr(model, chances)(inputs)
    return found, time.perf_counter() - began


def _run_falak(case: Case, task, target, train, inputs, folder):
    """Trains TablePredictor and returns one result per preset."""
    tables = importlib.import_module("falak_ml.tables")
    began = time.perf_counter()
    model = tables.TablePredictor(target, task=task).fit(
        train,
        preset=case.preset,
        time_limit=case.seconds,
        n_jobs=len(case.cores),
    )
    spent = time.perf_counter() - began
    model.save(folder / "model.falak")
    found, wait = _predict(model, task, inputs, "predict_chances")
    board = model.leaderboard().set_index("model")
    weights = board.loc[board["weight"] > 0, "weight"].round(3).to_dict()
    notes = {
        "weights": weights,
        "board": board.iloc[:, 0].round(5).to_dict(),
        "times": board["seconds"].round(1).to_dict(),
        "report": model.report(),
    }
    return [(case.preset, found, spent, wait, _size(folder), notes)]


def _yields(case: Case) -> tuple[str, ...]:
    """Names the presets that one training run gives results for."""
    if (case.tool, case.preset) == ("autogluon", "best"):
        return ("best", "high")
    return (case.preset,)


def _notes(model) -> dict:
    """Lists what AutoGluon trained and how it mixed the models."""
    board = model.leaderboard(silent=True)
    scores = dict(zip(board["model"], (-board["score_val"]).round(5)))
    return {"weights": {model.model_best: 1}, "board": scores}


def _run_autogluon(case: Case, task, target, train, inputs, folder):
    """Trains AutoGluon, taking high from best as only the refit differs."""
    tabular = importlib.import_module("autogluon.tabular")
    began = time.perf_counter()
    model = tabular.TabularPredictor(
        label=target,
        problem_type=task,
        eval_metric=_METRICS[task],
        path=str(folder / "model"),
    ).fit(
        train,
        presets=case.preset,
        time_limit=case.seconds,
        num_cpus=len(case.cores),
        num_gpus=0,
    )
    spent = time.perf_counter() - began
    found, wait = _predict(model, task, inputs, "predict_proba")
    results = [(case.preset, found, spent, wait, _size(folder), _notes(model))]
    if "high" in _yields(case):
        model.refit_full(set_best_to_refit_full=True)
        spent = time.perf_counter() - began - wait
        found, wait = _predict(model, task, inputs, "predict_proba")
        results.append(("high", found, spent, wait, None, _notes(model)))
    return results


_TOOLS = {"falak": _run_falak, "autogluon": _run_autogluon}


def run_case(case: Case, folder: pathlib.Path) -> None:
    """Trains one tool on one split and appends its scores to a file."""
    os.sched_setaffinity(0, case.cores)
    source = public_tables.SOURCES[case.table]
    train, test = public_tables.split(folder, case.table, case.repeat)
    target = source.target
    task = _task(source, pd.concat([train[target], test[target]]))
    actual, inputs = test[target], test.drop(columns=target)
    with tempfile.TemporaryDirectory(dir=folder) as scratch:
        results = _TOOLS[case.tool](
            case, task, target, train, inputs, pathlib.Path(scratch)
        )
    for preset, found, spent, wait, size, notes in results:
        record = case._asdict() | {
            "preset": preset,
            "rows": len(train),
            "loss": _loss(task, actual, found),
            "guess": _guess(task, train[target], actual),
            "fit_seconds": round(spent, 1),
            "predict_seconds": round(wait, 2),
            "test_rows": len(test),
            "bytes": size,
            **notes,
        }
        with open(folder / "results.jsonl", "a", encoding="utf-8") as file:
            file.write(json.dumps(record) + "\n")


def _start(case: Case, folder: pathlib.Path) -> None:
    """Runs one case in a fresh process and records a failure."""
    logs = folder / "logs"
    logs.mkdir(exist_ok=True)
    command = [sys.executable, __file__, "case", str(folder)]
    with open(logs / f"{case.key}.log", "w", encoding="utf-8") as log:
        done = subprocess.run(
            [*command, json.dumps(case)],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
    if done.returncode:
        with open(folder / "results.jsonl", "a", encoding="utf-8") as file:
            for preset in _yields(case):
                record = case._asdict() | {"preset": preset}
                record["error"] = done.returncode
                file.write(json.dumps(record) + "\n")


def _finished(folder: pathlib.Path) -> set[str]:
    """Lists cases that already have a result."""
    path = folder / "results.jsonl"
    if not path.exists():
        return set()
    names = Case._fields[:5]
    rows = map(json.loads, path.read_text(encoding="utf-8").splitlines())
    return {"-".join(str(row[name]) for name in names) for row in rows}


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Train one tool on many splits.")
    run.add_argument("folder", type=pathlib.Path)
    run.add_argument("--tool", choices=_TOOLS, required=True)
    run.add_argument("--presets", nargs="+", required=True)
    run.add_argument("--seconds", type=int, default=120)
    run.add_argument("--repeats", type=int, nargs="+", default=[0, 1, 2])
    run.add_argument("--tables", nargs="+", default=list(public_tables.SOURCES))
    run.add_argument("--cores", type=int, nargs="+", default=[0, 1])
    case = commands.add_parser("case", help="Used by run for each split.")
    case.add_argument("folder", type=pathlib.Path)
    case.add_argument("values")
    return parser.parse_args()


def main() -> None:
    """Runs every case that has no result yet."""
    args = _arguments()
    if args.command == "case":
        run_case(Case(*json.loads(args.values)), args.folder)
        return
    args.folder.mkdir(parents=True, exist_ok=True)
    for repeat in args.repeats:
        for table in args.tables:
            for preset in args.presets:
                case = Case(
                    args.tool,
                    preset,
                    args.seconds,
                    table,
                    repeat,
                    tuple(args.cores),
                )
                if case.key not in _finished(args.folder):
                    _start(case, args.folder)


if __name__ == "__main__":
    main()
