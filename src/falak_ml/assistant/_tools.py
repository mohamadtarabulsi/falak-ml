# SPDX-License-Identifier: SUL-1.0
"""The tools that an assistant sees, with the words that explain them."""

from collections import abc
from typing import Annotated, Any, Literal

import anyio
from mcp import types
from mcp.server import mcpserver
import pydantic

from falak_ml.assistant import _answers
from falak_ml.assistant import _options as options
from falak_ml.assistant import _runs
from falak_ml.assistant import access


class Tools:
    """The tools, which share the allowed folders and the runs."""

    def __init__(
        self, allowed: access.Access, runs: _runs.Runs, patience: float
    ):
        self._access = allowed
        self._folders = list(map(str, allowed.folders))
        self._runs = runs
        self._patience = patience

    async def _do(
        self,
        context: mcpserver.Context,
        task: str,
        prepare: abc.Callable[[], dict[str, Any]],
        long: bool = True,
    ) -> types.CallToolResult:
        """Checks the paths, starts a task and follows it."""
        try:
            arguments = await anyio.to_thread.run_sync(prepare)
            run = self._runs.start(task, arguments, long)
        except (ValueError, OSError) as error:
            return _answers.failed(str(error))
        return await _answers.follow(run, context, self._patience)

    async def list_files(
        self, context: mcpserver.Context
    ) -> types.CallToolResult:
        """List the tables and earlier results in the folders the user allowed.

        Use it when the user did not give the path of a file.
        """
        return await self._do(
            context, "list", lambda: {"folders": self._folders}, long=False
        )

    # Each option is one choice of the user.
    # pylint: disable-next=too-many-arguments,too-many-positional-arguments
    async def look_at_file(
        self,
        context: mcpserver.Context,
        file: options.File,
        target: options.Target = None,
        date: options.Date = None,
        series: options.Series = None,
        sheet: options.Sheet = None,
    ) -> types.CallToolResult:
        """Describe a table without training anything. Call this first.

        Returns the columns with examples, the calendar, the number of series,
        what a forecast would use, and problems in the rows.
        """
        return await self._do(
            context,
            "look",
            lambda: {
                "source": self._access.table(file),
                "target": target,
                "date": date,
                "series": series,
                "sheet": sheet,
            },
            long=False,
        )

    # pylint: disable-next=too-many-arguments,too-many-positional-arguments
    async def can_predict(
        self,
        context: mcpserver.Context,
        file: options.File,
        horizon: options.Horizon,
        target: options.Target = None,
        date: options.Date = None,
        series: options.Series = None,
        sheet: options.Sheet = None,
    ) -> types.CallToolResult:
        """Judge within seconds whether a forecast can beat a simple guess.

        Use it before a long forecast, or when the user asks if a table can be
        forecast at all. It trains no real model and saves nothing.
        """

        def prepare() -> dict[str, Any]:
            return {
                "source": self._access.table(file),
                "horizon": horizon,
                "target": target,
                "date": date,
                "series": series,
                "sheet": sheet,
            }

        return await self._do(context, "judge", prepare, long=False)

    # pylint: disable-next=too-many-arguments,too-many-positional-arguments
    async def forecast_file(
        self,
        context: mcpserver.Context,
        file: options.File,
        horizon: options.Horizon,
        target: options.Target = None,
        date: options.Date = None,
        series: options.Series = None,
        quality: options.Quality = "balanced",
        changes: options.Changes = None,
        sheet: options.Sheet = None,
        output: options.Output = None,
    ) -> types.CallToolResult:
        """Forecast a table with dates. Falak makes and explains every choice.

        It repairs faulty rows, compares models on past dates and mixes the
        best. The answer has a report with the error on past dates and the
        forecast with its range. Everything is saved in a new folder.
        """

        def prepare() -> dict[str, Any]:
            source = self._access.table(file)
            return {
                "source": source,
                "horizon": horizon,
                "target": target,
                "date": date,
                "series": series,
                "quality": quality,
                "changes": changes,
                "sheet": sheet,
                "folder": self._access.new_folder(output, source, "forecast"),
                "web": self._access.web,
            }

        return await self._do(context, "forecast", prepare)

    # pylint: disable-next=too-many-arguments,too-many-positional-arguments
    async def forecast_with_settings(
        self,
        context: mcpserver.Context,
        file: options.File,
        settings: Annotated[
            str,
            options.text(
                "The settings.json of an earlier forecast, or its folder"
            ),
        ],
        changes: options.Edits = None,
        sheet: options.Sheet = None,
        output: options.Output = None,
    ) -> types.CallToolResult:
        """Forecast again with the exact settings of an earlier forecast.

        Use it when new rows have arrived, or to change one choice, such as the
        horizon, and keep the others.
        """

        def prepare() -> dict[str, Any]:
            source = self._access.table(file)
            return {
                "source": source,
                "settings": self._access.settings(settings),
                "changes": changes,
                "sheet": sheet,
                "folder": self._access.new_folder(output, source, "forecast"),
            }

        return await self._do(context, "settings", prepare)

    # pylint: disable-next=too-many-arguments,too-many-positional-arguments
    async def predict_column(
        self,
        context: mcpserver.Context,
        file: options.File,
        target: Annotated[str, options.text("Column to predict")],
        new_rows: Annotated[
            str | None,
            options.text(
                "Table with rows to predict. Without it, the rows of file "
                "where target is blank are predicted"
            ),
        ] = None,
        ignore: options.Ignore = None,
        group: Annotated[
            str | None,
            options.text(
                "Column whose rows belong together, such as a customer with "
                "several rows"
            ),
        ] = None,
        time: Annotated[
            str | None,
            options.text(
                "Column with the time each row was known. Tests then use later "
                "rows than training"
            ),
        ] = None,
        metric: Annotated[
            str | None,
            options.text(
                "Score that ranks models: log_loss, accuracy, "
                "balanced_accuracy or roc_auc for classes, rmse or mae for "
                "numbers"
            ),
        ] = None,
        quality: options.Quality = "balanced",
        sheet: options.Sheet = None,
        new_sheet: Annotated[
            str | None,
            options.text(
                "Excel sheet of new_rows, or of file if new_rows is left out"
            ),
        ] = None,
        output: options.Output = None,
    ) -> types.CallToolResult:
        """Learn one column of a table from the others and fill its blanks.

        For questions such as which customers will leave or what a house costs.
        Use forecast_file for values over time. The answer has the score on
        rows that the models never saw, the inputs that matter most, and the
        predictions. Everything is saved in a new folder.
        """

        def prepare() -> dict[str, Any]:
            source = self._access.table(file)
            return {
                "source": source,
                "target": target,
                "new_rows": new_rows and self._access.table(new_rows),
                "new_sheet": new_sheet,
                "ignore": [ignore] if isinstance(ignore, str) else ignore,
                "group": group,
                "time": time,
                "metric": metric,
                "preset": quality,
                "sheet": sheet,
                "folders": self._folders,
                "folder": self._access.new_folder(
                    output, source, "predictions"
                ),
            }

        return await self._do(context, "predict", prepare)

    # pylint: disable-next=too-many-arguments,too-many-positional-arguments
    async def check_forecast(
        self,
        context: mcpserver.Context,
        forecasts: Annotated[
            str,
            options.text(
                "Folder of an earlier forecast, or a table with past forecasts "
                "from any program"
            ),
        ],
        actuals: Annotated[
            str | None,
            options.text("Table with the real values, if not in the same file"),
        ] = None,
        columns: options.Parts = None,
        combine: Annotated[
            Literal["sum", "mean", "last", "first", "min", "max"] | None,
            options.text(
                "How to turn daily real values into one for each week or month "
                "of the forecasts"
            ),
        ] = None,
        freq: Annotated[
            str | None,
            options.text(
                'Time between two dates, such as "D", "W-SUN" or "MS". Only '
                "needed if an error asks for it"
            ),
        ] = None,
        ahead: Annotated[
            int | None,
            options.text(
                "Periods between making a forecast and its date, if no column "
                "says so. 1 if left out"
            ),
        ] = None,
        level: Annotated[
            float | None,
            options.text("Share that the ranges promise to hold, such as 0.8"),
        ] = None,
        sheet: options.Sheet = None,
        actuals_sheet: options.ActualsSheet = None,
        output: options.Output = None,
    ) -> types.CallToolResult:
        """Compare past forecasts with what happened since.

        The answer says how far off they were, whether a simple guess would
        have done better, whether they lean high or low, whether the ranges
        held and what to do next. Everything is saved in a new folder.
        """

        def prepare() -> dict[str, Any]:
            source, settings = self._access.forecast(forecasts)
            chosen = {
                "combine": combine,
                "freq": freq,
                "ahead": ahead,
                "level": level,
            }
            if settings and not actuals:
                raise ValueError(
                    "A forecast holds no real values. Pass the table with what "
                    "happened since as actuals"
                )
            return {
                "source": source,
                "actuals": actuals and self._access.table(actuals),
                "settings": settings,
                "columns": columns,
                "options": chosen,
                "sheet": sheet,
                "actuals_sheet": actuals_sheet,
                "folder": self._access.new_folder(output, source, "check"),
            }

        return await self._do(context, "check", prepare)

    async def list_questions(
        self, context: mcpserver.Context, file: options.File
    ) -> types.CallToolResult:
        """List everything that Falak can find out from a table.

        Use it for anything but a forecast or a predicted column: whether a
        discount, campaign or ad spend worked, when customers leave, which
        ones are alike, what to recommend, what to order, which model is
        better, unusual days, cleaning. It trains nothing.
        """
        return await self._do(
            context,
            "questions",
            lambda: {"source": self._access.table(file)},
            long=False,
        )

    # pylint: disable-next=too-many-arguments,too-many-positional-arguments
    async def answer_question(
        self,
        context: mcpserver.Context,
        file: options.File,
        question: Annotated[
            int, pydantic.Field(ge=1, description="Number from list_questions")
        ],
        answers: Annotated[
            list[str] | None,
            options.text(
                "One text for each thing the question asks, in its order. An "
                "empty text takes the usual answer. Join several names with "
                "commas"
            ),
        ] = None,
        output: options.Output = None,
    ) -> types.CallToolResult:
        """Answer one of the questions from list_questions.

        The answer has the report and the first rows of the tables. Everything
        is saved in a new folder.
        """

        def prepare() -> dict[str, Any]:
            source = self._access.table(file)
            return {
                "source": source,
                "question": question,
                "answers": answers or [],
                "folders": self._folders,
                "folder": self._access.new_folder(output, source, "answer"),
            }

        return await self._do(context, "answer", prepare)

    async def find_guide(
        self,
        context: mcpserver.Context,
        words: Annotated[
            str, options.text("What the user wants to do, in a few words")
        ],
    ) -> types.CallToolResult:
        """Find the guide or command for anything else that Falak can do.

        Use it when no other tool fits, or when the user wants to write Python.
        """
        return await self._do(
            context, "guide", lambda: {"words": words}, long=False
        )

    async def open_result(
        self,
        context: mcpserver.Context,
        folder: Annotated[
            str, options.text("Folder that an earlier run wrote")
        ],
        file: Annotated[
            str,
            options.text("File in it, such as forecast.csv or settings.json"),
        ] = "report.txt",
        only: Annotated[
            dict[str, str] | None,
            options.text(
                "Values that rows of a table must have, such as "
                '{"Store": "Airport"}'
            ),
        ] = None,
        start: Annotated[
            int, pydantic.Field(ge=0, description="Rows of a table to skip")
        ] = 0,
    ) -> types.CallToolResult:
        """Read a saved result, to explain it or to see rows not shown before.

        report.txt holds the full report with every check that was made.
        """
        return await self._do(
            context,
            "open",
            lambda: {
                "files": self._access.results(folder),
                "file": file,
                "only": only,
                "start": start,
            },
            long=False,
        )

    async def wait_for_run(
        self, context: mcpserver.Context, run: options.Run
    ) -> types.CallToolResult:
        """Keep waiting for a run that was still running, and get its answer."""
        try:
            return await _answers.follow(
                self._runs.get(run), context, self._patience
            )
        except ValueError as error:
            return _answers.failed(str(error))

    async def stop_run(self, run: options.Run) -> types.CallToolResult:
        """Stop a run that the user no longer wants."""
        try:
            chosen = self._runs.get(run)
        except ValueError as error:
            return _answers.failed(str(error))
        chosen.stop()
        await anyio.to_thread.run_sync(chosen.done.wait)
        return _answers.of(chosen)
