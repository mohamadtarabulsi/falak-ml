# SPDX-License-Identifier: SUL-1.0
"""Predicts one column of an ordinary table from the others."""

from collections import abc
import dataclasses
import warnings

import numpy as np
import pandas as pd
from sklearn import base

from falak_ml import _other_names
from falak_ml.forecast import _callers
from falak_ml.forecast import _messy_text
from falak_ml.forecast import _saved
from falak_ml.forecast import data as sources
from falak_ml.tables import _answers
from falak_ml.tables import _blend
from falak_ml.tables import _budget
from falak_ml.tables import _columns
from falak_ml.tables import _doubts
from falak_ml.tables import _encoding
from falak_ml.tables import _folds
from falak_ml.tables import _importance
from falak_ml.tables import _last_fits
from falak_ml.tables import _lineup
from falak_ml.tables import _media_read
from falak_ml.tables import _media_tables
from falak_ml.tables import _new_rows
from falak_ml.tables import _quick
from falak_ml.tables import _repeats
from falak_ml.tables import _reports
from falak_ml.tables import _serving
from falak_ml.tables import _spellings
from falak_ml.tables import _training
from falak_ml.tables import media_settings


@dataclasses.dataclass(frozen=True, eq=False)
class _State:
    """Everything a fitted predictor needs, replaced as a whole.

    Parts predict new rows, and judges the test block they haven't seen. A
    clear gain over guessing is larger than chance alone would explain.
    """

    answers: _answers.Answers
    columns: tuple[_columns.Column, ...]
    parts: list[_serving.Part]
    judges: dict[int, _serving.Part]
    weights: dict[str, float]
    board: pd.DataFrame
    clear: bool
    held: pd.DataFrame
    failures: dict[str, str]
    unread: pd.DataFrame
    reader: _media_read.Reader | None
    doubts: tuple[str, ...] = ()
    gain: float | None = None


def _used(columns: tuple[_columns.Column, ...]) -> list[str]:
    """Names the inputs that models receive."""
    return [item.name for item in columns if item.role != "ignored"]


def _mixed(answers, actual, candidates: dict, last) -> dict[str, float]:
    """Weighs the models, without slow ones that hardly lower the error."""
    weights = _blend.choose(answers, actual, candidates)
    # Beside a pretrained model, no other model is slow.
    if any(map(_last_fits.reads, last.models.values())):
        return weights
    return _blend.lighten(answers, actual, candidates, weights)


@_other_names.explained(
    _other_names.TABLE_ARGUMENTS, _other_names.TABLE_METHODS
)
class TablePredictor(_saved.Saved):
    """Compares models on held-out rows and predicts with the best mix.

    Rows need no dates. For values that change over time, use a forecasting
    Predictor, or pass time so that models are tested on later rows only.
    """

    def __init__(
        self,
        target: str,
        *,
        task: str | None = None,
        metric: str | abc.Callable | None = None,
        group: str | None = None,
        time: str | None = None,
        roles: abc.Mapping[str, str] | None = None,
        media: media_settings.MediaSettings | None = None,
        sample_weight: str | None = None,
    ):
        """Names the column to predict and any exceptions to the defaults.

        Args:
            target: Column to predict.
            task: binary, multiclass or regression. Detected by default.
            metric: Score that ranks models. Classes use log_loss, accuracy,
                balanced_accuracy or, with two classes, roc_auc. Numbers use
                rmse or mae. The first of each is the default. Or pass a
                function of the answers and the predictions that is lower
                when they are better. For classes it gets the chances, one
                column per class.
            group: Column whose rows belong together, such as a customer.
                No group is split between training and test rows. It isn't
                used as an input.
            time: Column with the time each row was known. Tests then use
                later rows than training.
            roles: How to read chosen columns instead of detecting it, as
                number, category, date, text, image, document or ignored.
            media: How to read columns with photos, documents or long texts.
            sample_weight: Column that says how much each row counts in
                training. Scores count every row once. It isn't used as an
                input.
        """
        self._target = target
        self._task = task
        self._metric = metric
        self._group = group
        self._time = time
        self._roles = dict(roles or {})
        self._media = media or media_settings.MediaSettings()
        self._weight = sample_weight
        self._fit: _State | None = None

    @property
    def _state(self) -> _State:
        if self._fit is None:
            raise ValueError("Call fit first")
        return self._fit

    def _inputs(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Leaves out the answer, the groups and the weights of rows."""
        apart = [self._target, self._group, getattr(self, "_weight", None)]
        return frame.drop(columns=[name for name in apart if name in frame])

    def _read(
        self, data: sources.DataSource, known=(), labels=()
    ) -> tuple[pd.DataFrame, np.ndarray, str]:
        """Loads the rows with an answer and says where they were.

        Returns:
            The rows, their positions in the table and a sentence about
            answers that were written in several ways or as a code.
        """
        frame = sources.read_data(data).reset_index(drop=True)
        frame = _columns.convert(frame, [self._target], known)
        named = [self._target, self._group, self._time]
        missing = [name for name in named if name and name not in frame]
        if missing:
            raise ValueError(f"Missing columns: {missing}")
        rows = _answers.given(frame[self._target])
        codes = _answers.explained(frame[self._target])
        if len(rows) < len(frame):
            warnings.warn(
                f"Left out {len(frame) - len(rows):,} rows without an answer "
                f"in {self._target!r}",
                UserWarning,
                stacklevel=_callers.depth(),
            )
            frame = frame.iloc[rows].reset_index(drop=True)
        merged, note = _spellings.merge(frame[self._target], labels)
        note = " ".join(part for part in (note, codes) if part)
        return frame.assign(**{self._target: merged}), rows, note

    def fit(
        self,
        data: sources.DataSource,
        models: abc.Mapping[str, base.BaseEstimator] | None = None,
        *,
        preset: str = "balanced",
        folds: int = 5,
        time_limit: float | None = None,
        n_jobs: int | None = -1,
        keep: str = "blend",
    ) -> "TablePredictor":
        """Trains each model on several splits and chooses their mix.

        Args:
            data: Table or file with the target and input columns. Rows
                without an answer are left out, with a warning.
            models: Named scikit-learn models instead of a preset. They
                receive number and category columns that can hold gaps.
            preset: fast, balanced or best. best adds pretrained table
                models, which need the table-models extra and download
                weights.
            folds: Number of test blocks. Every row is tested once, except
                the earliest ones when time is set.
            time_limit: Seconds to train for. Boosted trees stop in time and
                slower models are left out. No limit by default.
            n_jobs: Folds to train at once, or -1 for one per processor.
            keep: "blend" keeps the models of the best mix. "all" keeps every
                model, so that predict and leaderboard can use each one.

        Returns:
            This predictor. A failed fit keeps the previous one.
        """
        if keep not in ("blend", "all"):
            raise ValueError(f"keep must be 'blend' or 'all', not {keep!r}")
        budget = _budget.Budget(time_limit)
        frame, rows, note = self._read(data)
        target = frame[self._target]
        answers = _answers.Answers.prepare(
            target, self._task, self._metric, note
        )
        inputs = self._inputs(frame)
        columns = _columns.inspect(inputs, self._roles, files=True)
        minor = _encoding.minor(columns)
        lineup = (
            _lineup.models(len(answers.labels), preset, minor)
            if models is None
            else _lineup.custom(models, answers.classes)
        )
        encoded = answers.encode(target)
        media = _media_tables.read(
            inputs, columns, self._media, _media_tables.folder_of(data)
        )
        media = media.at(rows)
        _media_tables.warn_unread(media.unread)
        splits, groups, copied = self._split(
            frame, media, encoded, answers.classes, folds
        )
        table = _training.Table(
            media.frame,
            encoded,
            answers,
            media.columns,
            groups,
            ordered=self._time is not None,
            weights=self._weights(frame),
        )
        encoded_folds = table.encode(splits, n_jobs)
        table, encoded_folds, doubts = _doubts.review(
            table,
            encoded_folds,
            table.check_leaks(encoded_folds[-1], self._target),
            self._target,
            _quick.scorer(table, lineup, n_jobs, budget),
            budget,
            look=self._group is None and self._time is None,
        )
        table.plan_ahead(lineup, encoded_folds[-1], budget)
        results = table.compare(lineup, encoded_folds, n_jobs, budget)
        self._fit = self._settle(
            table, media, results, rows, copied + doubts, keep, n_jobs, budget
        )
        return self

    def _split(
        self,
        frame: pd.DataFrame,
        media: _media_tables.Media,
        encoded: np.ndarray,
        classes: bool,
        folds: int,
    ) -> tuple[list[_folds.Split], np.ndarray | None, tuple[str, ...]]:
        """Chooses the rows of each test, with rows that belong together.

        Returns:
            The splits, the group of each row if there are any, and what to
            tell the user about copies.
        """
        if self._time is not None:
            times = frame[self._time]
            return _folds.split(encoded, classes, folds, times=times), None, ()
        groups = None if self._group is None else frame[self._group]
        groups, found = _media_tables.together(
            media, groups, encoded if classes else None, folds
        )
        if found is not None:
            warnings.warn(found, UserWarning, stacklevel=_callers.depth())
        copies, copied = _repeats.together(
            frame[_used(media.columns)], encoded, classes, groups, folds
        )
        if groups is None:
            splits = _folds.split(encoded, classes, folds, copies=copies)
            return splits, copies, copied
        if copies is not None:
            groups = pd.Series(copies)
        splits = _folds.split(encoded, classes, folds, groups)
        return splits, pd.factorize(groups)[0], copied

    def _weights(self, frame: pd.DataFrame) -> np.ndarray | None:
        """Reads how much each row counts."""
        name = self._weight
        if name is None:
            return None
        if name not in frame:
            raise ValueError(f"Missing columns: {[name]}")
        weights = _messy_text.plain_numbers(frame[name])
        weights = weights.to_numpy(dtype=float, na_value=np.nan)
        if not (np.isfinite(weights) & (weights >= 0)).all():
            raise ValueError(f"{name} needs a number from 0 up in every row")
        if not weights.any():
            raise ValueError(f"{name} is 0 in every row")
        return weights

    def _settle(
        self, table, media, results, rows, doubts, keep, jobs, budget
    ) -> _State:
        """Keeps the mix only if it beats every single model."""
        answers, actual = table.answers, table.target[results.rows]
        candidates = {
            name: values
            for name, values in results.predictions.items()
            if name != "average"
        }
        if not candidates:
            raise ValueError(f"No model could be trained: {results.failures}")
        scored = dict(results.predictions)
        # The weights for one block of rows are chosen on the others.
        if len(candidates) > 1 and len(results.parts) > 1:
            scored["ensemble"] = _blend.honest(
                answers, actual, candidates, results.folds
            )
        board = _reports.board(answers, actual, scored, results.seconds)
        best = board.loc[board["model"] != "average", "model"].iat[0]
        weights = {best: 1.0}
        if best == "ensemble":
            weights = _mixed(answers, actual, candidates, results.parts[-1])
        board["weight"] = board["model"].map(weights).fillna(0.0)
        judges = dict(enumerate(results.parts))
        if self._time is not None:
            judges = results.latest(actual)
            doubts += _doubts.latest(
                answers, actual, scored[best], results.folds
            )
        kept = candidates if keep == "all" else weights
        judges = {fold: part.keep(kept) for fold, part in judges.items()}
        chosen, spare = list(judges.values()), set()
        if self._time is None:
            spare = _last_fits.spare(
                chosen, results.seconds, results.encoding, jobs, budget
            )
        parts = table.serve(chosen, jobs, spare)
        held = _reports.held(answers, actual, scored[best], results)
        gain = _reports.gain(answers, actual, scored[best], scored["average"])
        held["row"] = rows[held["row"]]
        return _State(
            answers,
            table.columns,
            parts,
            judges,
            weights,
            board,
            _reports.clear(gain),
            held,
            results.failures,
            media.unread,
            media.reader and media.reader.keep(_used(table.columns)),
            doubts,
            gain,
        )

    def _seen(self, frame: pd.DataFrame, data) -> pd.DataFrame:
        """Reads the photos and documents of a table with known columns."""
        reader = self._state.reader
        if reader is None:
            return frame
        frame, unread = reader.read(frame, _media_tables.folder_of(data))
        _media_tables.warn_unread(unread)
        return frame

    def _kept(self) -> list[str]:
        """Names the models that can predict new rows."""
        parts = self._state.parts
        return list(
            dict.fromkeys(name for part in parts for name in part.models)
        )

    def _mix(self, model: str | None) -> dict[str, float]:
        """Returns the weights of the best mix, or one model alone."""
        if model is None or model == "ensemble":
            return self._state.weights
        kept = self._kept()
        if model in kept:
            return {model: 1.0}
        advice = "Choose one of these"
        if model in set(self._state.board["model"]):
            advice = "Fit with keep='all' to use the others"
        raise ValueError(f"{model!r} isn't in {kept}. {advice}")

    def _predicted(
        self, data: sources.DataSource, model: str | None = None
    ) -> np.ndarray:
        """Averages the chosen models over new rows."""
        state, weights = self._state, self._mix(model)
        rows = sources.read_data(data)
        frame = _columns.convert(rows, known=state.columns)
        used = _used(state.columns)
        missing = [name for name in used if name not in frame]
        if missing:
            raise ValueError(f"Missing columns: {missing}")
        encoders = [part.encoder for part in state.parts]
        _new_rows.warn(state.columns, rows, encoders)
        return _serving.average(
            state.parts, self._seen(frame, data), state.answers, weights
        )

    def predict(
        self, data: sources.DataSource, *, model: str | None = None
    ) -> pd.Series:
        """Returns the likeliest class or the expected number per row.

        Args:
            data: Table or file with the input columns.
            model: Name of one model in the leaderboard. The best mix by
                default.
        """
        values, answers = self._predicted(data, model), self._state.answers
        found = values[:, 0]
        if answers.classes:
            labels = pd.Index(answers.labels)
            found = labels[answers.name(values)]
        index = data.index if isinstance(data, pd.DataFrame) else None
        return pd.Series(found, index=index, name=self._target)

    def predict_chances(
        self, data: sources.DataSource, *, model: str | None = None
    ) -> pd.DataFrame:
        """Returns the chance of each class, one column per class.

        Args:
            data: Table or file with the input columns.
            model: Name of one model in the leaderboard. The best mix by
                default.
        """
        answers = self._state.answers
        if not answers.classes:
            raise ValueError("Chances need a column of classes")
        index = data.index if isinstance(data, pd.DataFrame) else None
        return pd.DataFrame(
            self._predicted(data, model),
            index=index,
            columns=list(answers.labels),
        )

    def predict_range(
        self, data: sources.DataSource, *, level: float = 0.8
    ) -> pd.DataFrame:
        """Returns the expected number with a lower and an upper bound.

        The range is as wide as the errors on held-out rows. It covers about
        the requested share of new rows that resemble the training rows, but
        has the same width for every row.
        """
        if self._state.answers.classes:
            raise ValueError("Ranges need a column of numbers")
        point = self.predict(data)
        margin = _reports.margin(self._state.held, level)
        return pd.DataFrame(
            {
                "prediction": point,
                "lower": point - margin,
                "upper": point + margin,
            }
        )

    @property
    def target(self) -> str:
        """Name of the column that is predicted."""
        return self._target

    def leaderboard(
        self, data: sources.DataSource | None = None
    ) -> pd.DataFrame:
        """Ranks models by their score on held-out rows.

        The row named average always predicts the class shares or the mean.
        The ensemble was scored with weights chosen on other rows.

        Args:
            data: New rows with known answers to score instead. It ranks the
                models that were kept, which are all of them after fit with
                keep="all".
        """
        state = self._state
        if data is None:
            return state.board.copy()
        actual, found = self._scored(data)
        table = _reports.board(state.answers, actual, found)
        table["weight"] = table["model"].map(state.weights).fillna(0.0)
        return table

    def evaluate(self, data: sources.DataSource) -> dict[str, float]:
        """Scores the predictions for new rows with known answers.

        Args:
            data: Table or file with the target and input columns. Use rows
                that weren't in the training table.

        Returns:
            Every score of the task by name, the chosen metric first. Errors
            and log loss are better when they are lower, the rest when they
            are higher.
        """
        actual, found = self._scored(data, blend_only=True)
        return self._state.answers.scores(actual, found["ensemble"])

    def _scored(self, data: sources.DataSource, blend_only: bool = False):
        """Predicts rows with known answers with each kept model."""
        state = self._state
        frame, _, _ = self._read(data, state.columns, state.answers.labels)
        actual = state.answers.encode(frame[self._target])
        frame = self._seen(frame, data)
        names = state.weights if blend_only else self._kept()
        found = _serving.each(state.parts, frame, state.answers, names)
        mix = _blend.mix(found, state.weights)
        if blend_only:
            return actual, {"ensemble": mix}
        if len(state.weights) > 1:
            found["ensemble"] = mix
        usual = state.answers.shares or [state.held["actual"].mean()]
        found["average"] = np.tile(np.asarray(usual, float), (len(actual), 1))
        return actual, found

    def columns(self) -> pd.DataFrame:
        """Lists how each input was read and what was changed."""
        columns = self._state.columns
        return pd.DataFrame(
            {
                part: [getattr(item, part) for item in columns]
                for part in ("name", "role", "note")
            }
        )

    def unread_files(self) -> pd.DataFrame:
        """Lists training files that couldn't be read, with the reason."""
        return self._state.unread.copy()

    def held_out_predictions(self) -> pd.DataFrame:
        """Returns the training rows as predicted by models not fit on them."""
        return self._state.held.copy()

    def importance(
        self, data: sources.DataSource, *, repeats: int = 3
    ) -> pd.DataFrame:
        """Ranks inputs by how much shuffling each one hurts the score.

        Inputs that repeat each other share their importance. A value near
        zero means that the models do about as well without the input. It
        doesn't mean that changing the input changes the answer.

        Args:
            data: Training table, where each row is judged by models that
                were not trained on it, or other rows with known answers. If
                time is set, only the latest training rows are judged.
            repeats: Shuffles per input.

        Returns:
            One row per input with the average rise of the loss and its
            lowest and highest value over the shuffles. Accuracy and ROC AUC
            are counted as losses by taking them from one.
        """
        state = self._state
        frame, rows, _ = self._read(data, state.columns, state.answers.labels)
        if repeats < 1:
            raise ValueError("Expected at least one shuffle")
        answers = state.answers
        target = answers.encode(frame[self._target])
        frame = self._seen(frame, data)
        return _importance.rank(
            self._judges(frame, rows),
            frame,
            target,
            answers,
            state.weights,
            _used(state.columns),
            repeats,
        )

    def _judges(self, frame: pd.DataFrame, rows: np.ndarray):
        """Pairs rows with models that have not been trained on them."""
        places = self._fit_rows(frame, rows)
        if places is None:
            return [(self._state.parts, np.arange(len(frame)))]
        folds = self._state.held["fold"].to_numpy()
        return [
            ([part], places[folds == fold])
            for fold, part in self._state.judges.items()
        ]

    def _fit_rows(
        self, frame: pd.DataFrame, rows: np.ndarray
    ) -> np.ndarray | None:
        """Finds the tested rows if this is the training table."""
        held = self._state.held
        places = pd.Index(rows).get_indexer(held["row"])
        if len(held) < 2 or (places < 0).any():
            return None
        found = frame[self._target].to_numpy()[places]
        return places if bool((found == held["actual"]).all()) else None

    def report(self) -> str:
        """Explains the result in plain sentences."""
        state = self._state
        return _reports.explain(
            self._target,
            state.answers,
            state.columns,
            state.board,
            state.clear,
            state.failures,
            state.held,
            state.doubts,
        )

    def beats_guess(self, tried: int = 1) -> bool:
        """Says whether the gain over a simple guess is more than chance.

        Args:
            tried: Number of columns that were tried as the answer before you
                picked this one. The best of many needs a larger gain.
        """
        gain = getattr(self._state, "gain", None)
        if gain is None:
            return bool(self._state.clear)
        return _reports.clear(gain, tried)

    def doubts(self) -> list[str]:
        """Lists what to check before the model is used."""
        return list(getattr(self._state, "doubts", ()))

    def _ready(self) -> object:
        state = self._state
        parts = {field.name for field in dataclasses.fields(_State)}
        # Files of version 0.7 hold no doubts, those before 0.11 no gain.
        if vars(state).keys() | {"doubts", "gain"} != parts:
            raise ValueError("Saved by another version of Falak ML. Fit again.")
        return state
