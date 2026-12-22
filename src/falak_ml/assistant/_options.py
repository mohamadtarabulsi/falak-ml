# SPDX-License-Identifier: SUL-1.0
"""Options that several tools share, with the words that explain them."""

from typing import Annotated, Any, Literal

import pydantic


def text(description: str) -> pydantic.fields.FieldInfo:
    """Explains an option to the assistant."""
    return pydantic.Field(description=description)


File = Annotated[
    str, text("Path of a table: CSV, TSV, Excel, JSON, Parquet or Feather")
]
Sheet = Annotated[str | None, text("Excel sheet, if not the first one")]
Output = Annotated[
    str | None,
    text(
        "New folder for the results, by default beside the table. An existing "
        "folder is never replaced"
    ),
]
Horizon = Annotated[
    str, text('How far ahead, such as "4 weeks", "3 months" or "30" rows')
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
    list[str] | None,
    text(
        "Columns that name a series, such as store and product. An empty list "
        "means a single series. Found by itself if left out"
    ),
]
Quality = Annotated[
    Literal["fast", "balanced", "best"],
    text("How long to look for good models"),
]
Changes = Annotated[
    dict[str, Any] | None,
    text(
        "Settings to replace, named as in settings.json. Examples: "
        '{"level": 0.95} for wider ranges, {"lowest": 0} for values that '
        'can\'t be negative, {"combine": "mean"} to average rows of one period'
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
