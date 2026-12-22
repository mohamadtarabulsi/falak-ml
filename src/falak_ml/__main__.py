# SPDX-License-Identifier: SUL-1.0
# Python requires this module name for package execution with -m.
# pylint: disable=invalid-name
"""Forecast and predict from a table, and check what a model is worth."""

from __future__ import annotations

import argparse
from collections import abc
import csv
import dataclasses
import hashlib
import importlib
import io
import json
import pathlib
import sys
import typing

try:
    import joblib
except ModuleNotFoundError as error:
    if error.name != "joblib":
        raise
    joblib = None

from falak_ml import _arguments
from falak_ml import _commands
from falak_ml import _output
from falak_ml import dataset
from falak_ml import leakage
from falak_ml import monitoring
from falak_ml import schema
from falak_ml._commands import start

try:
    from falak_ml import training
    from falak_ml import experiments
    from falak_ml import reporting
    from falak_ml import forecasting
    from falak_ml import leaderboard
except ModuleNotFoundError as error:
    if error.name not in ("sklearn", "joblib"):
        raise
    training = None
# pylint: enable=invalid-name


def _column(task: str) -> str:
    return "p_1" if task == "binary" else "prediction"


def _save_predictions(
    path: pathlib.Path, result: training.Evaluation, task: str
) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ("fold", "row", "decision_time", "actual", _column(task))
        )
        for row in result.predictions:
            writer.writerow(
                (
                    row.fold,
                    row.row,
                    row.decision_time.isoformat(),
                    row.actual,
                    row.prediction,
                )
            )


def _train(args: argparse.Namespace) -> None:
    if args.block_size is not None and not args.report:
        raise ValueError("--block-size requires --report")
    paths = [
        path
        for path in (
            args.report,
            args.predictions,
            args.save_model,
            args.record,
        )
        if path
    ]
    spec = schema.load(args.schema) if args.schema else None
    columns = args.features or (spec.names if spec else ("signal", "activity"))
    with _output.create_many(*paths) as pending:
        files = iter(pending)
        data = dataset.read_csv(
            args.csv, features=columns, target=args.target, schema=spec
        )
        model = training.make_model(task=args.task, kind=args.model)
        windows = {
            "train_days": args.train_days,
            "test_days": args.test_days,
            "embargo_days": args.embargo_days,
        }
        if args.report:
            report = reporting.analyze(
                data,
                model=model,
                task=args.task,
                block_size=args.block_size,
                **windows,
            )
            result = report.evaluation
            next(files).write_text(report.html(), encoding="utf-8")
        if args.record:
            path = pending[-1]
            result, _ = experiments.run(
                path.parent,
                data,
                filename=path.name,
                kind=args.model,
                task=args.task,
                **windows,
            )
            if args.report and report.evaluation != result:
                raise ValueError("Report and recorded evaluation disagree")
        elif not args.report:
            result = training.evaluate(
                data, model=model, task=args.task, **windows
            )
        if args.predictions:
            _save_predictions(next(files), result, args.task)
        if args.save_model:
            fitted = training.refit(
                data, model=model, task=args.task, evaluation=result
            )
            model_path = next(files)
            with model_path.open("wb") as stream:
                joblib.dump(fitted, stream)
            with model_path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
    print(
        f"{result.folds} folds, {len(result.predictions)} held-out predictions"
    )
    print(f"{result.metric} {result.score:.4f}")
    baseline = "prevalence" if args.task == "binary" else "median"
    print(f"Training {baseline} baseline {result.reference_score:.4f}")
    print(f"Loss reduction {result.reference_score - result.score:+.4f}")
    if args.save_model:
        print(f"Model SHA-256 {digest}")
        cutoff = fitted.last_label_end.isoformat()
        print(f"Refit on {len(data.x)} rows. Use after {cutoff}.")


def _load(
    path: pathlib.Path, expected: str | None = None
) -> training.FittedModel:
    if expected is not None:
        if len(expected) != 64 or any(
            c not in "0123456789abcdefABCDEF" for c in expected
        ):
            raise ValueError("Expected a 64-digit hexadecimal model SHA-256")
        # Decode the exact bytes we verified, even if the path changes.
        payload = path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != expected.lower():
            raise ValueError("Model SHA-256 mismatch")
        source = io.BytesIO(payload)
    else:
        source = path.open("rb")
    with source as stream:
        try:
            fitted = joblib.load(stream)
        # Pickle protocols and estimator versions raise different errors when
        # decoding corrupt or incompatible artifacts. Preserve the cause.
        except Exception as error:
            raise ValueError(f"Could not load model from {path}") from error
    if not isinstance(fitted, training.FittedModel):
        raise ValueError(f"Expected a falak-ml model in {path}")
    return fitted


def _write(
    stream: typing.TextIO,
    task: str,
    rows: abc.Iterable[tuple],
    newline: str = "\r\n",
) -> None:
    writer = csv.writer(stream, lineterminator=newline)
    writer.writerow(("row", "decision_time", _column(task)))
    writer.writerows(rows)


def _predict(args: argparse.Namespace) -> None:
    fitted = _load(args.trusted_model, args.model_sha256)
    data = dataset.read_csv(
        args.csv, features=fitted.features, target=None, schema=fitted.schema
    )
    values = fitted.predict(data)
    rows = (
        (index, time.isoformat(), float(values[index]))
        for index, time in enumerate(data.decision_times)
    )
    if not args.output:
        # Windows turns each \n into \r\n on its way to the terminal.
        _write(sys.stdout, fitted.task, rows, "\n")
        return
    with (
        _output.create_many(args.output) as pending,
        pending[0].open("w", encoding="utf-8", newline="") as stream,
    ):
        _write(stream, fitted.task, rows)


def _monitor(args: argparse.Namespace) -> None:
    fitted = _load(args.trusted_model, args.model_sha256)
    if fitted.baseline is None:
        raise ValueError("Refit with monitoring support before using monitor")
    data = dataset.read_csv(
        args.csv,
        features=fitted.features,
        schema=fitted.schema,
        target=fitted.baseline.target if args.labeled else None,
    )
    limits = monitoring.Thresholds(
        max_drift=args.max_drift,
        max_loss=args.max_loss,
        max_loss_increase=args.max_loss_increase,
        max_target_drift=args.max_target_drift,
        max_loss_drift=args.max_loss_drift,
        max_abs_bias=args.max_abs_bias,
        min_samples=args.min_samples,
    )
    report = monitoring.compare(
        fitted.baseline,
        data,
        predictions=fitted.predict(data, allow_extrapolation=True),
        thresholds=limits,
        as_of=dataset.parse_time(args.as_of) if args.as_of else None,
    )
    print(json.dumps(report.to_dict(), allow_nan=False, sort_keys=True))
    if report.status != "ok":
        raise SystemExit({"alert": 1, "insufficient_data": 3}[report.status])


def _scan(args: argparse.Namespace) -> None:
    spec = schema.load(args.schema) if args.schema else None
    columns = args.features or (spec.names if spec else ("signal", "activity"))
    data = dataset.read_csv(
        args.csv, features=columns, target=args.target, schema=spec
    )
    findings = leakage.scan(data)
    result = {
        "status": "review" if findings else "ok",
        "observations": len(data.x),
        "features": data.features,
        "findings": [dataclasses.asdict(item) for item in findings],
    }
    print(json.dumps(result, allow_nan=False, sort_keys=True))
    if findings:
        raise SystemExit(1)


def _verify(args: argparse.Namespace) -> None:
    config = experiments.read(args.record)["config"]
    data = dataset.read_csv(
        args.csv,
        features=config["features"],
        target=config["target"],
        schema=schema.load(args.schema) if args.schema else None,
    )
    result = experiments.verify(args.record, data)
    print(
        f"Verified {len(result.predictions)} predictions. "
        f"{result.metric} {result.score:.4f}"
    )


def _compare(args: argparse.Namespace) -> None:
    result = experiments.compare(args.first, args.second)
    print(json.dumps(result, allow_nan=False, sort_keys=True))


def _forecast(args: argparse.Namespace) -> None:
    if len(args.models) != len(set(args.models)):
        raise ValueError("Model names must be unique")
    with args.csv.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream, strict=True)
        header = rows.fieldnames
        if not header or len(set(header)) != len(header):
            raise ValueError("Expected a nonempty CSV with unique columns")
        sample = forecasting.daily_series(
            rows, lags=args.lags, horizon=args.horizon
        )
    entries = leaderboard.evaluate(
        sample.data,
        train_days=args.train_days,
        test_days=args.test_days,
        embargo_days=args.embargo_days,
        block_size=args.block_size,
        models={
            name: training.make_model(task="regression", kind=name)
            for name in args.models
        },
        baseline=args.baseline,
    )
    first = entries[0]
    result = {
        "metric": first.evaluation.metric,
        "horizon": sample.horizon,
        "baseline": args.baseline or "training_median",
        "baseline_score": first.gap.benchmark_score,
        "predictions": first.gap.observations,
        "folds": first.evaluation.folds,
        "block_size": first.gap.block_size,
        "confidence": first.gap.confidence,
        "models": [
            {
                "model": entry.name,
                "score": entry.evaluation.score,
                "difference": entry.gap.difference,
                "lower": entry.gap.lower,
                "upper": entry.gap.upper,
            }
            for entry in entries
        ],
    }
    print(json.dumps(result, allow_nan=False, sort_keys=True))


def _run_module(module: str, args: argparse.Namespace) -> None:
    """Loads optional packages only for the command that needs them."""
    try:
        importlib.import_module(f"falak_ml.{module}").execute(args)
    except ImportError as error:
        if error.name in ("pandas", "sklearn", "joblib"):
            raise ValueError(
                "Install forecasting support with "
                'python -m pip install "falak-ml[forecast]"'
            ) from error
        raise ValueError(str(error)) from error


def main() -> None:
    """Runs a CSV workflow from the command line.

    Raises:
        SystemExit: Missing dependencies, invalid arguments, data or files.
    """
    if isinstance(sys.stdout, io.TextIOWrapper):
        # Windows saves printed text in an encoding that lacks most letters.
        # Escape a name it can't write instead of failing after the training.
        sys.stdout.reconfigure(errors="backslashreplace")
    parser = _arguments.build_parser(__doc__)
    args = parser.parse_args(start.routed(sys.argv[1:]))
    if args.command is None:
        parser.print_help()
        return
    modules = {"forecast-panel": "forecast.cli"}
    for name, module in _commands.MODULES.items():
        modules[name] = f"_commands.{module}"
    if args.command not in ("scan", *modules) and (
        training is None or joblib is None
    ):
        parser.error(
            "Install training support with "
            'python -m pip install "falak-ml[train]"'
        )
    try:
        handlers = {
            "train": _train,
            "predict": _predict,
            "monitor": _monitor,
            "scan": _scan,
            "verify": _verify,
            "compare": _compare,
            "forecast": _forecast,
        }
        if args.command in modules:
            _run_module(modules[args.command], args)
        else:
            handlers[args.command](args)
    except (ValueError, OSError, ArithmeticError, csv.Error) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
