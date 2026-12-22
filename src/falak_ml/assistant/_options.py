# SPDX-License-Identifier: SUL-1.0
"""Options that several tools share, with the words that explain them."""

from typing import Annotated, Any, Literal

import pydantic
from pydantic import fields


def text(description: str) -> fields.FieldInfo:
    """Explains an option to the assistant."""
    return pydantic.Field(description=description)


File = Annotated[
    str, text("Path of a table: CSV, TSV, Excel, JSON, Parquet or Feather")
]
Sheet = Annotated[str | None, text("Excel sheet, if not the first one")]
ActualsSheet = Annotated[
    str | None,
    text(
        "Excel sheet of actuals, or of forecasts if the real values are on "
        "another sheet there"
    ),
]
Output = Annotated[
    str | None,
    text(
        "New folder for the results, by default beside the table. An existing "
        "folder is never replaced"
    ),
]
Horizon = Annotated[
    str | int,
    text(
        "How far ahead of the last date with a value: a time such as "
        '"4 weeks" or "3 months", or a number of periods'
    ),
]
Target = Annotated[
    str | list[str] | None,
    text("Column to forecast. Found by itself if left out"),
]
Date = Annotated[
    str | list[str] | None,
    text("Column with the dates, or the year, month and day columns"),
]
Series = Annotated[
    str | list[str] | None,
    text(
        "Columns that name a series, such as store and product. An empty list "
        "means a single series. Found by itself if left out"
    ),
]
Ignore = Annotated[
    str | list[str] | None,
    text("Columns to leave out, such as those known only later"),
]
Quality = Annotated[
    Literal["fast", "balanced", "best"],
    text("How long to look for good models"),
]
Changes = Annotated[
    dict[str, Any] | None,
    text(
        "Settings to replace, named as in settings.json. Examples: "
        '{"freq": "weekly"} for one value per week, {"level": 0.95} for wider '
        'ranges, {"lowest": 0} for values that can\'t be negative, '
        '{"combine": "mean"} to average rows of one period'
    ),
]
Edits = Annotated[
    dict[str, Any] | None,
    text(
        'Settings to replace, such as {"horizon": "4 weeks"} or '
        '{"level": 0.95}. Another freq needs forecast_file'
    ),
]
Run = Annotated[str, text("The run of an answer with status running")]
_Part = Literal[
    "date",
    "item",
    "forecast",
    "actual",
    "made",
    "ahead",
    "model",
    "lower",
    "upper",
    "price",
]
Parts = Annotated[
    dict[_Part, str | list[str]] | None,
    text(
        "Columns with unusual names, such as "
        '{"forecast": "Plan", "actual": "Sold", "item": ["Store", "SKU"]}. '
        "made is the date when a forecast was made, ahead the number of "
        "periods before its date, price the value of one unit"
    ),
]
