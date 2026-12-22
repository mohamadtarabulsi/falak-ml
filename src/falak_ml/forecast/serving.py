# SPDX-License-Identifier: SUL-1.0
"""Scores portable regressions from CSV or serves one locally over HTTP."""

import argparse
from collections import abc
import pathlib

from falak_ml import _output
from falak_ml.forecast import serving_http
from falak_ml.forecast import serving_model
from falak_ml.forecast.data import read_data
from falak_ml.forecast.persistence import load_regression


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    template = commands.add_parser("template", help="Write future keys to CSV")
    predict = commands.add_parser("predict", help="Write predictions to CSV")
    serve = commands.add_parser("serve", help="Serve locally on 127.0.0.1")
    for command in (template, predict, serve):
        command.add_argument(
            "model", type=pathlib.Path, help="Regression archive"
        )
        command.add_argument(
            "--trusted",
            action="store_true",
            help="Open a model that stores Python objects, which can run code",
        )
    for command in (template, predict):
        command.add_argument(
            "--horizon", type=int, help="Last period to include"
        )
        command.add_argument(
            "--output", type=pathlib.Path, required=True, help="New CSV path"
        )
    predict.add_argument(
        "--future", type=pathlib.Path, help="Completed future CSV"
    )
    serve.add_argument("--port", type=int, default=8765, help="Default 8765")
    return parser


def main(argv: abc.Sequence[str] | None = None) -> None:
    """Runs one batch job or serves until interrupted."""
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        fitted = load_regression(args.model, trusted=args.trusted)
        if args.command == "serve":
            with serving_http.Server(fitted, args.port) as server:
                print(
                    f"Serving http://127.0.0.1:{server.server_port}", flush=True
                )
                try:
                    server.serve_forever()
                except KeyboardInterrupt:
                    return
            return
        scorer = serving_model.Scorer(fitted)
        if args.command == "template":
            result = scorer.template(args.horizon)
        else:
            future = read_data(args.future) if args.future else None
            result = scorer.predict(args.horizon, future)
        with _output.create_many(args.output) as (path,):
            result.to_csv(path, index=False)
    except (OSError, ValueError, TypeError, ArithmeticError) as exc:
        parser.error(str(exc)[:500])


if __name__ == "__main__":
    main()
