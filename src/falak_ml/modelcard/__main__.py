# SPDX-License-Identifier: SUL-1.0
# Python requires the __main__ module name for package execution with -m.
# pylint: disable=invalid-name
"""Run with python -m falak_ml.modelcard RUN_DIRECTORY OUTPUT."""

import argparse
import pathlib

from falak_ml import modelcard


def main() -> None:
    """Render a saved run as Markdown or HTML.

    Raises:
        SystemExit: The arguments, run records or destination are invalid.
    """
    parser = argparse.ArgumentParser(
        description="Write a model card using only the stored run records."
    )
    parser.add_argument(
        "run_directory", type=pathlib.Path, help="Directory of run JSON files"
    )
    parser.add_argument(
        "output", type=pathlib.Path, help="Destination ending in .md or .html"
    )
    args = parser.parse_args()
    try:
        modelcard.write_report(args.run_directory, args.output)
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
