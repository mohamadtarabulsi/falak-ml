# SPDX-License-Identifier: SUL-1.0
"""Lists the questions that a table can answer, each with its command."""

import dataclasses
import pathlib

import pandas as pd

from falak_ml import forecast
from falak_ml._commands import _asking
from falak_ml._commands import _guesses
from falak_ml._commands import _judged
from falak_ml.assistant import _look
from falak_ml.forecast import _auto_plan
from falak_ml.forecast import _column_roles
from falak_ml.forecast import _plain_words
from falak_ml.recommend import _events
from falak_ml.tables import _answers
from falak_ml.tables import _columns
from falak_ml.tables import _media_cells

# How far ahead to look unless the user says so, in periods.
_AHEAD = {"h": 48, "D": 14, "B": 10, "W": 8, "M": 6, "Q": 4, "Y": 3}
_FEWEST_ALIKE = 20
_FEWEST_PLACES = 5
_FEWEST_TRIED = 30
_MOST_GAPS = 3
# More rows than this would take minutes and tell nothing new.
_ENOUGH_ROWS = 50_000


@dataclasses.dataclass(frozen=True)
class Overview:
    """What a file holds and what it can answer, the likeliest first.

    Attributes:
        lines: What to print about the file.
        questions: What it can answer.
        table: Its rows with numbers and dates read, or None for a model.
        periods: What a forecast found out about the table, such as its date
            and freq, or nothing if it can't be forecast.
    """

    lines: list[str]
    questions: list[_asking.Question]
    table: pd.DataFrame | None = None
    periods: dict = dataclasses.field(default_factory=dict)


ELSE = _asking.Question(
    "Something else. Describe it and get the command or guide",
    ("find", _asking.Blank("What do you want to do?", "text")),
)


def _places(data: pd.DataFrame, file: str) -> list[_asking.Question]:
    """Asks about tests in some places while the others stay the same."""
    names = tuple(map(str, data["unique_id"].unique()))
    if len(names) < _FEWEST_PLACES:
        return []
    return [
        _asking.Question(
            f"Did something that started in some of the {len(names):,} work?",
            (
                *("effect", file, "--unit"),
                _asking.Blank("Where did it start?", "names", options=names),
                "--start",
                _asking.Blank("On which date, such as 2026-03-01?", "text"),
            ),
        ),
        _asking.Question(
            "Where should I try something new first? Plans a fair test",
            (
                *("effect", file, "--days"),
                _asking.Blank("How many days should it last?", "text", "28"),
                "--size",
                _asking.Blank("Smallest effect worth finding?", "text", "0.05"),
            ),
        ),
    ]


def _dated(
    data: pd.DataFrame, file: str, picked: tuple
) -> list[_asking.Question]:
    """Asks about the values themselves instead of the next ones."""
    return [
        _asking.Question(
            "Which days are far from usual?", ("unusual", file, *picked)
        ),
        _asking.Question(
            "Is the data clean? Repairs it and lists every change",
            ("clean", file, *picked),
        ),
        *([] if picked else _places(data, file)),
        _asking.Question(
            "Can I decide every setting? Needs settings.json from a forecast",
            ("advanced", file, _asking.Blank("Which settings file?", "file")),
        ),
    ]


def _future(plan: _auto_plan.Plan, data: pd.DataFrame, file: str):
    """Asks what comes next, if the history is long enough to test that.

    Args:
        plan: Choices so far. A target among the fixed ones is a guess.
        data: Table with a row per period and series.
        file: Path of the table.
    """
    freq, target = plan.values["freq"], plan.values["target"]
    most = _auto_plan.reach(_auto_plan.usual_length(data, freq)[0])
    if not most:
        return []
    name = str(freq).partition("-")[0]
    ahead = min(most, _AHEAD.get(name, _AHEAD.get(name[:1], 12)))
    period = f"{ahead} {_plain_words.unit(ahead, freq)}"
    subject = target if isinstance(target, str) else "each column"
    horizon = _asking.Blank("How far ahead?", "text", str(ahead))
    guess, picked = plan.fixed.get("target"), ()
    if guess:
        column = _asking.Blank("Which column matters to you?", default=guess)
        picked = ("--target", column)
    questions = [
        _asking.Question(
            f"What comes next? Forecasts {subject}, such as {period} ahead",
            ("auto", file, *picked, "--horizon", horizon),
            f"it has a value per date, and enough of them to test {period}",
        ),
        _asking.Question(
            "Is a forecast worth it? Answers in seconds, before training",
            ("can-predict", file, *picked, "--horizon", horizon),
        ),
        _asking.Question(
            "How much should I order? Needs a second table with the stock",
            (
                *("order-plan", file, *picked, "--stock"),
                _asking.Blank("Which file holds the stock?", "file"),
                "--lead-time",
                _asking.Blank("Days from order to delivery?", "text", "7"),
            ),
        ),
    ]
    count = data["unique_id"].nunique()
    if count >= _FEWEST_ALIKE and not picked:
        questions.append(
            _asking.Question(
                f"Which of the {count:,} are alike?", ("groups", file)
            )
        )
    return questions + _dated(data, file, picked)


def _gaps(
    frame: pd.DataFrame, file: str, answer: str
) -> list[_asking.Question]:
    """Offers to fill in the columns that lack some values, answer first."""
    found = []
    for name in sorted(frame, key=lambda name: name != answer):
        try:
            count = len(frame) - len(_answers.given(frame[name]))
        except ValueError:
            continue
        if count:
            words = "blank cells" if count > 1 else "blank cell"
            found.append(
                _asking.Question(
                    f"What belongs in the {count:,} {words} of {name}?",
                    ("table", file, "--target", str(name)),
                    "the rows with a value can teach the others",
                )
            )
    return found[:_MOST_GAPS]


def _blanks(
    frame: pd.DataFrame, file: str, answer: str, sure: bool
) -> tuple[list[_asking.Question], list[_asking.Question]]:
    """Splits the questions about blank cells into likely and other ones.

    Facts are often missing. People ask about the blank cells of the answer,
    or of the only column that has some.
    """
    gaps = _gaps(frame, file, answer)
    if gaps and answer in gaps[0].command:
        return gaps[:1], gaps[1:]
    return ([], gaps) if sure or len(gaps) > 1 else (gaps, [])


def unanswered(frame: pd.DataFrame) -> str:
    """Names the column whose blank cells people want to have filled in."""
    gaps, _ = _blanks(frame, "", *_guesses.answer(frame))
    return gaps[0].command[-1] if gaps else ""


def _changed(frame: pd.DataFrame, file: str) -> _asking.Question:
    """Asks whether something that was done to some rows had an effect."""
    treated = _guesses.first(frame, "treated")
    result = _guesses.first(frame, "result", (treated,))
    named = _guesses.strength(treated, "treated") > 1
    if named and not result and not _guesses.answer(frame)[1]:
        # What was measured after it usually comes last.
        result = str(frame.columns[-1])
    if treated and result:
        return _asking.Question(
            f"Did {treated} change {result}?",
            ("effect", file, "--treatment", treated, "--outcome", result),
            f"{treated} says who got something and {result} what came of it",
        )
    return _asking.Question(
        "Did a discount, campaign or treatment change something?",
        (
            *("effect", file, "--treatment"),
            _asking.Blank("Which column says who got it?", default=treated),
            "--outcome",
            _asking.Blank("Which column may have changed?", default=result),
        ),
    )


def _when(frame: pd.DataFrame, file: str) -> _asking.Question:
    """Asks when something happens to each row."""
    event = _guesses.first(frame, "event")
    time = _guesses.first(frame, "time", (event,))
    if event and _guesses.strength(time, "time") > 1:
        return _asking.Question(
            f"When will it happen? {event} says if it did and {time} the time",
            ("time-to-event", file, "--duration", time, "--event", event),
            "it has a time for every row and says if it happened",
        )
    return _asking.Question(
        "When will it happen, such as a customer leaving?",
        (
            *("time-to-event", file, "--duration"),
            _asking.Blank("Which column holds the time so far?", default=time),
            "--event",
            _asking.Blank("Which column says if it happened?", default=event),
        ),
    )


def _others(
    known: pd.DataFrame,
    file: str,
    date: str | None,
    gaps: list[_asking.Question],
) -> _asking.Question:
    """Asks whether one column follows from the others."""
    answer, sure = _guesses.answer(known)
    # A column with blank cells has a question of its own.
    asked = {part for gap in gaps for part in gap.command}
    answer = "" if answer in asked else answer
    likely = _guesses.guesses(known, asked)
    # Without a likely answer, name every guess.
    several = " or ".join(likely) or "one of them"
    subject = answer if answer and sure else several
    # Dated rows are tested on later dates than the ones they learn from.
    later = ("--time", date) if date else ()
    return _asking.Question(
        f"Can the other columns predict {subject}?",
        (
            *("table", file, "--target"),
            _asking.Blank(
                "Which column should it predict?",
                default=answer,
                likely=likely,
            ),
            *later,
        ),
        "each row is one case with facts about it",
    )


def _every(
    frame: pd.DataFrame, file: str, date: str | None
) -> list[_asking.Question]:
    """Offers to try all columns if there are enough rows to test that."""
    if len(frame) < _FEWEST_TRIED:
        return []
    return [
        _asking.Question(
            "What can be predicted here? Tries every column",
            ("explore", file, *(("--time", date) if date else ())),
            "each row is one case with facts about it",
        )
    ]


def _rows(
    frame: pd.DataFrame, file: str, date: str | None = None
) -> list[_asking.Question]:
    """Asks about a table with one row per customer, order or machine."""
    known = frame.drop(columns=date) if date else frame
    gaps, later = _blanks(frame, file, *_guesses.answer(known))
    predict, when = _others(known, file, date, gaps), _when(frame, file)
    sure = _guesses.answer(known)[1]
    alike = []
    if len(frame) >= _FEWEST_ALIKE:
        alike = [
            _asking.Question("Which rows are alike?", ("groups", file)),
            _asking.Question(
                "Which rows are unusual?", ("unusual", file, "--rows")
            ),
        ]
    # A column called time is there to be asked about. Tenure may not be.
    timed = _guesses.timed(_guesses.first(frame, "time"))
    changed = _changed(frame, file)
    every = _every(frame, file, date)
    questions = [*gaps, changed, predict, when, *alike]
    if not sure:
        # Without a likely answer, the rows themselves count.
        questions = [*gaps, changed, when, *alike, predict]
    elif timed:
        questions = [*gaps, changed, when, predict, *alike]
    questions += [*every, *later]
    questions.append(
        _asking.Question(
            "Is a model that I already have right about these rows?",
            (
                "check-model",
                _asking.Blank("Which file holds the model?", "file"),
                *(file, "--trusted"),
            ),
        )
    )
    return sorted(questions, key=lambda question: not question.ready)


def _spend(frame: pd.DataFrame, file: str) -> list[_asking.Question]:
    """Recognizes money spent on several channels beside the sales."""
    channels = _guesses.channels(frame)
    sales = _guesses.first(frame, "result", channels)
    if len(channels) < 2 or not sales:
        return []
    return [
        _asking.Question(
            f"What did {_plain_words.listed(channels)} add to {sales}?",
            ("effect", file, "--spend", *channels, "--sales", sales),
            "it has the money spent on several channels beside the sales",
        )
    ]


def _bought(frame: pd.DataFrame, file: str) -> list[_asking.Question]:
    """Recognizes records of who bought or saw what."""
    try:
        _events.find_columns(frame, {})
    except ValueError:
        return []
    return [
        _asking.Question(
            "What should each customer see next?",
            ("recommend", file),
            "each row says who bought or saw what",
        )
    ]


def _named(
    question: _asking.Question, names: tuple[str, ...]
) -> _asking.Question:
    """Lists the columns to choose from in each blank for a column."""
    command = [
        (
            dataclasses.replace(part, options=names)
            if getattr(part, "kind", "") == "column"
            else part
        )
        for part in question.command
    ]
    return dataclasses.replace(question, command=tuple(command))


def part(frame: pd.DataFrame) -> pd.DataFrame:
    """Takes enough rows of a large table to see what it can answer.

    Whole customers or stores stay together, as a few of their dates would
    look like no calendar at all.
    """
    if len(frame) <= _ENOUGH_ROWS:
        return frame
    most = len(frame) / _column_roles.FEWEST
    kinds = {
        name: frame[name].nunique()
        for name in frame
        if _column_roles.is_label(frame[name], str(name))
    }
    kinds = {name: count for name, count in kinds.items() if 1 < count <= most}
    if not kinds:
        return frame.head(_ENOUGH_ROWS)
    values = frame[max(kinds, key=kinds.get)]
    sizes = values.value_counts(sort=False).reindex(values.dropna().unique())
    kept = sizes.index[sizes.cumsum() <= _ENOUGH_ROWS]
    # One store alone can have more rows than enough.
    return frame[values.isin([*kept, sizes.index[0]])].head(_ENOUGH_ROWS)


def _plain(frame: pd.DataFrame) -> pd.DataFrame:
    """Drops photos and lists, whose cells can't be compared."""
    held = [name for name in frame if _media_cells.holds_objects(frame[name])]
    return frame.drop(columns=held)


def overview(path: pathlib.Path) -> Overview:
    """Reads a table and finds what it can answer.

    Args:
        path: CSV, Excel, Parquet or JSON file.

    Returns:
        A few lines about the table and the questions.

    Raises:
        ValueError: If a few cells, such as a total, have no date.
    """
    frame, file = forecast.read_data(path), str(path)
    lines = [f"{len(frame):,} rows and {frame.shape[1]:,} columns."]
    names = tuple(str(name) for name in frame)
    frame = part(_plain(frame))
    typed = _columns.convert(frame)
    questions = [
        *_judged.questions(frame, typed, file),
        *_spend(typed, file),
        *_bought(frame, file),
    ]
    plan, data = _guesses.periods(frame, typed)
    future = [] if data is None else _future(plan, data, file)
    # Rows that share a date and a name are orders or customers, not periods.
    if future and (plan.values["combine"] is None or questions):
        lines += _look.roles(plan)
        future[1:1] = _judged.prices(frame, file)
        questions += future
    else:
        date = plan.values.get("date") if future else None
        # A year beside a month can't order the rows of a table by itself.
        date = date if isinstance(date, str) else None
        questions += [*_rows(typed, file, date), *future]
    questions = [_named(question, names) for question in [*questions, ELSE]]
    return Overview(lines, questions, typed, plan.values if future else {})
