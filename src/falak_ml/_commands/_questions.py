# SPDX-License-Identifier: SUL-1.0
"""Lists the questions that a table can answer, each with its command."""

import dataclasses
import pathlib

import pandas as pd

from falak_ml import forecast
from falak_ml._commands import _guesses
from falak_ml.assistant import _look
from falak_ml.forecast import _auto_plan
from falak_ml.forecast import _past_columns
from falak_ml.forecast import _past_subject
from falak_ml.forecast import _plain_words
from falak_ml.recommend import _events
from falak_ml.tables import _answers
from falak_ml.tables import _columns

# How far ahead to look unless the user says so, in periods.
_AHEAD = {"h": 48, "D": 14, "B": 10, "W": 8, "M": 6, "Q": 4, "Y": 3}
_FEWEST_ALIKE = 20
_FEWEST_PLACES = 5
_MOST_GAPS = 3


@dataclasses.dataclass(frozen=True)
class Blank:
    """Part of a command that the user can change or has to fill in.

    Attributes:
        prompt: What to ask.
        kind: column, file, text or names. Names are several of the options.
        default: Answer if the user presses Enter, or nothing.
        options: Possible names. For a column, those of the table.
    """

    prompt: str
    kind: str = "column"
    default: str = ""
    options: tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True)
class Question:
    """Something the table can answer.

    Attributes:
        text: The question in the user's words.
        command: Arguments of the program, with a Blank for each unknown.
    """

    text: str
    command: tuple[str | Blank, ...]

    @property
    def ready(self) -> bool:
        """Says whether nothing is left to ask."""
        return all(
            isinstance(part, str) or part.default for part in self.command
        )


@dataclasses.dataclass(frozen=True)
class Overview:
    """What a file holds and what it can answer, the likeliest first."""

    lines: list[str]
    questions: list[Question]


ELSE = Question(
    "Something else. Describe it and get the command or guide",
    ("find", Blank("What do you want to do?", "text")),
)


def _places(data: pd.DataFrame, file: str) -> list[Question]:
    """Asks about tests in some places while the others stay the same."""
    names = tuple(map(str, data["unique_id"].unique()))
    if len(names) < _FEWEST_PLACES:
        return []
    return [
        Question(
            f"Did something that started in some of the {len(names):,} work?",
            (
                *("effect", file, "--unit"),
                Blank("Where did it start?", "names", options=names),
                "--start",
                Blank("On which date, such as 2026-03-01?", "text"),
            ),
        ),
        Question(
            "Where should I try something new first? Plans a fair test",
            (
                *("effect", file, "--days"),
                Blank("How many days should it last?", "text", "28"),
                "--size",
                Blank("Smallest effect worth finding?", "text", "0.05"),
            ),
        ),
    ]


def _dated(data: pd.DataFrame, file: str, picked: tuple) -> list[Question]:
    """Asks about the values themselves instead of the next ones."""
    return [
        Question("Which days are far from usual?", ("unusual", file, *picked)),
        Question(
            "Is the data clean? Repairs it and lists every change",
            ("clean", file, *picked),
        ),
        *([] if picked else _places(data, file)),
        Question(
            "Can I decide every setting? Needs settings.json from a forecast",
            ("advanced", file, Blank("Which settings file?", "file")),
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
    horizon = Blank("How far ahead?", "text", str(ahead))
    guess, picked = plan.fixed.get("target"), ()
    if guess:
        column = Blank("Which column matters to you?", default=guess)
        picked = ("--target", column)
    questions = [
        Question(
            f"What comes next? Forecasts {subject}, such as {period} ahead",
            ("auto", file, *picked, "--horizon", horizon),
        ),
        Question(
            "Is a forecast worth it? Answers in seconds, before training",
            ("can-predict", file, *picked, "--horizon", horizon),
        ),
        Question(
            "How much should I order? Needs a second table with the stock",
            (
                *("order-plan", file, *picked, "--stock"),
                Blank("Which file holds the stock?", "file"),
                "--lead-time",
                Blank("Days from order to delivery?", "text", "7"),
            ),
        ),
    ]
    count = data["unique_id"].nunique()
    if count >= _FEWEST_ALIKE and not picked:
        questions.append(
            Question(f"Which of the {count:,} are alike?", ("groups", file))
        )
    return questions + _dated(data, file, picked)


def _gaps(frame: pd.DataFrame, file: str) -> list[Question]:
    """Offers to fill in the columns that lack some of their values."""
    found = []
    for name in frame:
        try:
            count = len(frame) - len(_answers.given(frame[name]))
        except ValueError:
            continue
        if count:
            words = "blank cells" if count > 1 else "blank cell"
            found.append(
                Question(
                    f"What belongs in the {count:,} {words} of {name}?",
                    ("table", file, "--target", str(name)),
                )
            )
    return found[:_MOST_GAPS]


def _changed(frame: pd.DataFrame, file: str) -> Question:
    """Asks whether something that was done to some rows had an effect."""
    treated = _guesses.first(frame, "treated")
    result = _guesses.first(frame, "result", (treated,))
    named = _guesses.strength(treated, "treated") > 1
    if named and not result and not _guesses.answer(frame)[1]:
        # What was measured after it usually comes last.
        result = str(frame.columns[-1])
    if treated and result:
        return Question(
            f"Did {treated} change {result}?",
            ("effect", file, "--treatment", treated, "--outcome", result),
        )
    return Question(
        "Did a discount, campaign or treatment change something?",
        (
            *("effect", file, "--treatment"),
            Blank("Which column says who got it?", default=treated),
            "--outcome",
            Blank("Which column may have changed?", default=result),
        ),
    )


def _when(frame: pd.DataFrame, file: str) -> Question:
    """Asks when something happens to each row."""
    event = _guesses.first(frame, "event")
    time = _guesses.first(frame, "time", (event,))
    if event and _guesses.strength(time, "time") > 1:
        return Question(
            f"When will it happen? {event} says if it did and {time} the time",
            ("time-to-event", file, "--duration", time, "--event", event),
        )
    return Question(
        "When will it happen, such as a customer leaving?",
        (
            *("time-to-event", file, "--duration"),
            Blank("Which column holds the time so far?", default=time),
            "--event",
            Blank("Which column says if it happened?", default=event),
        ),
    )


def _others(
    frame: pd.DataFrame, file: str, date: str | None, gaps: list[Question]
) -> Question:
    """Asks whether one column follows from the others."""
    known = frame.drop(columns=date) if date else frame
    answer = _guesses.answer(known)[0]
    # A column with blank cells has a question of its own.
    answer = "" if any(answer in gap.command for gap in gaps) else answer
    subject = answer or "one of them"
    # Dated rows are tested on later dates than the ones they learn from.
    later = ("--time", date) if date else ()
    return Question(
        f"Can the other columns predict {subject}?",
        (
            *("table", file, "--target"),
            Blank("Which column should it predict?", default=answer),
            *later,
        ),
    )


def _rows(
    frame: pd.DataFrame, file: str, date: str | None = None
) -> list[Question]:
    """Asks about a table with one row per customer, order or machine."""
    gaps = _gaps(frame, file)
    predict, when = _others(frame, file, date, gaps), _when(frame, file)
    sure = _guesses.answer(frame.drop(columns=date) if date else frame)[1]
    alike = []
    if len(frame) >= _FEWEST_ALIKE:
        alike = [
            Question("Which rows are alike?", ("groups", file)),
            Question("Which rows are unusual?", ("unusual", file, "--rows")),
        ]
    # A column called time is there to be asked about. Tenure may not be.
    timed = _guesses.timed(_guesses.first(frame, "time"))
    changed = _changed(frame, file)
    questions = [*gaps, changed, predict, when, *alike]
    if not sure:
        # Without a likely answer, the rows themselves count.
        questions = [*gaps, changed, when, *alike, predict]
    elif timed:
        questions = [*gaps, changed, when, predict, *alike]
    questions.append(
        Question(
            "Is a model that I already have right about these rows?",
            (
                "check-model",
                Blank("Which file holds the model?", "file"),
                *(file, "--trusted"),
            ),
        )
    )
    return sorted(questions, key=lambda question: not question.ready)


def _spend(frame: pd.DataFrame, file: str) -> list[Question]:
    """Recognizes money spent on several channels beside the sales."""
    channels = _guesses.channels(frame)
    sales = _guesses.first(frame, "result", channels)
    if len(channels) < 2 or not sales:
        return []
    return [
        Question(
            f"What did {_plain_words.listed(channels)} add to {sales}?",
            ("effect", file, "--spend", *channels, "--sales", sales),
        )
    ]


def _past(
    frame: pd.DataFrame, typed: pd.DataFrame, file: str
) -> list[Question]:
    """Recognizes forecasts that were made before."""
    try:
        parts = ("date", "forecast", "actual")
        names = _past_columns.find(frame, {}, parts).names["forecast"]
    except ValueError:
        names = []
    names = [names] if isinstance(names, str) else names
    # The one number beside the sales may as well be a price.
    if any(map(_past_subject.is_forecast, names)):
        return [
            Question(
                "Were these forecasts any good?", ("check-forecasts", file)
            )
        ]
    if (pair := _guesses.models(typed)) is None:
        return []
    live, new = pair
    return [
        Question(
            f"Is {new} better than {live}?",
            (
                *("model-trial", file, "--live", live, "--new", new),
                *("--actual", _guesses.first(typed, "actual")),
            ),
        )
    ]


def _bought(frame: pd.DataFrame, file: str) -> list[Question]:
    """Recognizes records of who bought or saw what."""
    try:
        _events.find_columns(frame, {})
    except ValueError:
        return []
    return [
        Question("What should each customer see next?", ("recommend", file))
    ]


def _named(question: Question, names: tuple[str, ...]) -> Question:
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


def overview(path: pathlib.Path) -> Overview:
    """Reads a table and finds what it can answer.

    Args:
        path: CSV, Excel, Parquet or JSON file.

    Returns:
        A few lines about the table and the questions.
    """
    frame, file = forecast.read_data(path), str(path)
    lines = [f"{len(frame):,} rows and {frame.shape[1]:,} columns."]
    typed = _columns.convert(frame)
    questions = [
        *_past(frame, typed, file),
        *_spend(typed, file),
        *_bought(frame, file),
    ]
    plan, data = _guesses.periods(frame, typed)
    future = [] if data is None else _future(plan, data, file)
    # Rows that share a date and a name are orders or customers, not periods.
    if future and (plan.values["combine"] is None or questions):
        lines += _look.roles(plan)
        questions += future
    else:
        date = plan.values.get("date") if future else None
        questions += [*_rows(typed, file, date), *future]
    names = tuple(str(name) for name in frame)
    return Overview(lines, [_named(q, names) for q in [*questions, ELSE]])
