# SPDX-License-Identifier: SUL-1.0
"""Freeze a bounded vocabulary from published rows of a Polars panel."""

from __future__ import annotations

from collections import abc
import dataclasses
import inspect
from typing import Any, TYPE_CHECKING

from falak_ml.forecast import (
    _horizon_features,
    _polars_labels,
    _validation,
    polars_design,
    polars_input,
    polars_options,
    polars_source,
)
from falak_ml.forecast.data import _library
from falak_ml.forecast.polars_fit import fit_polars

if TYPE_CHECKING:
    import polars as pl

    from falak_ml.forecast.polars_fitted import PolarsFitted


def _published(frame: pl.DataFrame, freq: str | int) -> pl.Series:
    if "known_at" not in frame:
        raise ValueError(
            "Missing known_at. Add the date on which each planned label was "
            "published, which must be before its ds"
        )
    # pylint: disable-next=protected-access
    return polars_input._times(frame["known_at"], freq)


def split(
    data: polars_input.Source,
    fields: polars_input.Columns,
    categorical: abc.Sequence[str],
    freq: str | int,
) -> tuple[pl.DataFrame, polars_input.Columns, tuple[str, ...]]:
    """Separates labels from numeric fields and normalizes the row keys.

    Returns:
        The loaded rows, the numeric fields that remain and the columns that
        attach must add back after those fields are read.
    """
    if not isinstance(categorical, abc.Sequence) or isinstance(
        categorical, str
    ):
        raise ValueError("categorical requires a sequence of column names")
    Schema(fields, tuple((key, ()) for key in categorical))
    raw = polars_source.load(data)
    names = tuple(categorical)
    if missing := set(names).difference(raw.columns):
        raise ValueError(f"Missing categorical columns {sorted(missing)}")
    numeric = dataclasses.replace(
        fields,
        **{
            role: tuple(
                key for key in getattr(fields, role) if key not in names
            )
            for role in ("known", "past", "static")
        },
    )
    # pylint: disable=protected-access
    columns = [
        polars_input.identifiers(raw),
        polars_input._times(raw["ds"], freq),
        *(_polars_labels.read(raw, key) for key in names),
    ]
    if fields.known and not numeric.known:
        columns.append(_published(raw, freq))
        names += ("known_at",)
    return raw.with_columns(columns), numeric, names


def attach(
    frame: pl.DataFrame, raw: pl.DataFrame, names: tuple[str, ...]
) -> pl.DataFrame:
    """Adds label columns to numeric rows without changing their order."""
    keys = ["unique_id", "ds"]
    return frame.join(
        raw.select(*keys, *names), on=keys, how="left", maintain_order="left"
    )


@dataclasses.dataclass(frozen=True)
class Schema:
    """Original roles and one indicator per fitted level plus unseen.

    With partial, some leads ignore planned columns, so a plan may leave
    labels out.
    """

    fields: polars_input.Columns
    entries: tuple[tuple[str, tuple[str, ...]], ...]
    partial: bool = False

    def __post_init__(self) -> None:
        names = set()
        for key, levels in self.entries:
            if (
                not isinstance(key, str)
                or key not in self.fields.known + self.fields.extra
            ):
                raise ValueError(
                    "Expected distinct categorical covariates. Also list "
                    f"{key!r} in known, past or static"
                )
            if key in names:
                raise ValueError(
                    "Expected distinct categorical covariates. "
                    f"{key!r} is listed twice"
                )
            names.add(key)
            if any(
                not isinstance(label, str) or not label.strip()
                for label in levels
            ) or sorted(set(levels)) != list(levels):
                raise ValueError("Invalid categorical vocabulary")
        if not names:
            raise ValueError("Expected at least one categorical covariate")
        source = self.fields.known + self.fields.extra + self.fields.groups
        encoded = set(self.expand(names))
        if encoded.intersection(source):
            raise ValueError("Categorical indicator name collision")

    def expand(self, keys: abc.Iterable[str]) -> tuple[str, ...]:
        """Resolve source feature names to their complete indicator blocks."""
        blocks = {
            key: tuple(
                f"_cat_{key}_{index}" for index in range(len(values) + 1)
            )
            for key, values in self.entries
        }
        return tuple(name for key in keys for name in blocks.get(key, (key,)))

    def encode(
        self,
        data: polars_input.Source,
        keys: tuple[str, ...],
        *,
        check_static: bool = True,
        planned: bool = True,
    ) -> pl.DataFrame:
        """Transform fields without treating labels as selectors.

        Set planned to False for history that may omit scheduled labels.
        """
        frame = polars_source.load(data)
        entries = [entry for entry in self.entries if entry[0] in keys]
        used = {key for key, _ in entries}
        if set(self.expand(used)).intersection(frame.columns):
            raise ValueError("Categorical indicator name collision")
        optional = () if planned else self.fields.known
        missing = used.difference(frame.columns)
        if required := missing.difference(optional):
            raise ValueError(f"Missing columns {sorted(required)}")
        indicators = []
        for key, levels in entries:
            if key not in optional:
                self.complete(frame, key)
            if key not in missing:
                indicators.extend(self._block(frame, key, levels, check_static))
        return frame.drop(used - missing).with_columns(indicators)

    def _block(
        self,
        frame: pl.DataFrame,
        key: str,
        levels: tuple[str, ...],
        check_static: bool,
    ) -> list[pl.Series]:
        """Indicate each fitted label, then any label that wasn't fitted."""
        labels = _polars_labels.read(frame, key)
        if check_static and key in self.fields.static:
            _polars_labels.fixed(frame, key, labels, levels)
        values = [labels == label for label in levels]
        values.append(~labels.is_in(list(levels)))
        numeric = _library("polars").Float64
        return [
            value.cast(numeric).alias(name)
            for value, name in zip(values, self.expand((key,)), strict=True)
        ]

    def complete(self, frame: pl.DataFrame, key: str) -> None:
        """Require labels in every row that a model reads."""
        planned = key in self.fields.known
        if (planned and not self.partial) or (not planned and "y" in frame):
            _polars_labels.complete(frame, key, planned)

    def arguments(
        self,
        raw: pl.DataFrame,
        options: dict[str, Any],
        leads: abc.Sequence[int],
    ) -> dict[str, Any]:
        """Expand role declarations and selections together."""
        args = dict(options)
        for role in ("known", "past", "static"):
            args[role] = self.expand(getattr(self.fields, role))
        inputs = _horizon_features.normalize(
            args.get("known_by_horizon"),
            self.fields.known,
            leads,
            args.get("strategy", "direct"),
        )
        args["known_by_horizon"] = {
            lead: self.expand(names) for lead, names in inputs
        }
        args["data"] = self.encode(
            raw, self.fields.known + self.fields.extra, check_static=False
        )
        return args


class Folds:
    """Relearn the feature schema precisely at rolling refit boundaries."""

    def __init__(
        self,
        data: polars_input.Source,
        models: polars_options.Models | None,
        horizon: int | abc.Sequence[int],
        categorical: abc.Sequence[str],
        max_categories: int,
        gap: int | None,
        options: dict[str, Any],
    ):
        if not isinstance(categorical, abc.Sequence) or isinstance(
            categorical, str
        ):
            raise ValueError("categorical requires a sequence of column names")
        self._fields = polars_input.columns(
            options.get("known", ()),
            options.get("past", ()),
            options.get("static", ()),
            (),
            tuple(options.get("groupby", ())),
            options.get("sample_weight"),
        )
        self._keys = tuple(categorical)
        self._roles = Schema(
            self._fields,
            tuple((key, ()) for key in self._keys),
            bool(options.get("known_by_horizon")),
        )
        self._cap = _validation.positive(max_categories, "max_categories")
        self._gap = gap
        self.models = polars_options.resolve_models(models)
        self._options = dict(options, models=self.models, horizon=horizon)
        self._leads = polars_options.normalize_leads(horizon)
        if gap:
            self._leads = tuple(gap + lead for lead in self._leads)
        self.horizon = self._leads[-1]
        self._raw = polars_source.load(data)
        freq = options.get("freq", "D")
        base = polars_input.read(self._raw, polars_input.Columns(), freq)
        self.panel = polars_input.align(base, freq, 1)
        missing = set(self._keys).difference(self._raw.columns)
        if missing:
            raise ValueError(f"Missing categorical columns {sorted(missing)}")
        # Sort by parsed timestamps, including offsets in CSV input.
        parsed = self._raw.with_columns(
            polars_input.identifiers(self._raw),
            polars_input._times(
                self._raw["ds"], freq
            ),  # pylint: disable=protected-access
        ).sort("unique_id", "ds")
        columns = [_polars_labels.read(parsed, key) for key in self._keys]
        if set(self._keys).intersection(self._fields.known):
            columns.append(_published(parsed, freq))
        self._samples = self.panel.frame.with_columns(columns)
        for key in self._keys:
            self._roles.complete(self._samples, key)
        static = tuple(key for key in self._keys if key in self._fields.static)
        polars_input.check_groups(
            self._samples, polars_input.Columns(static=static)
        )
        self._design: polars_design.Design | None = None
        self.schema: Schema | None = None

    @property
    def plan(self) -> Folds:
        """Expose the effective rolling horizon to the CV scheduler."""
        return self

    def arguments(self, origin: int) -> tuple[Schema, dict[str, Any]]:
        """Select rows by release time before counting or discovering labels."""
        engine = _library("polars")
        valid = (
            (engine.col("step") < origin)
            & (engine.col("release") <= origin)
            & engine.col("y").is_not_null()
        )
        history = self._options.get("max_history")
        if history is not None:
            valid &= engine.col("step") >= origin - _validation.positive(
                history, "max_history"
            )
        released = self._samples.filter(valid)
        entries = []
        for key in self._keys:
            source = released
            if key in self._fields.known:
                source = source.filter(
                    engine.col("known_at") < engine.col("ds")
                )
            levels = source[key].drop_nulls().unique()
            if len(levels) > self._cap:
                raise ValueError(
                    f"{key} exceeds max_categories={self._cap} with "
                    f"{len(levels)} labels. Raise the limit to keep them all"
                )
            entries.append((key, tuple(sorted(levels.to_list()))))
        schema = Schema(self._fields, tuple(entries), self._roles.partial)
        return schema, schema.arguments(self._raw, self._options, self._leads)

    def fit(
        self, origin: int, *, retain: bool, keep_last_n: int | None = None
    ) -> PolarsFitted:
        """Build the ordinary Polars design with this origin's indicators."""
        schema, arguments = self.arguments(origin)
        bound = inspect.signature(fit_polars).bind(**arguments)
        bound.apply_defaults()
        params = bound.arguments
        params.pop("fitted")
        if params.pop("keep_last_n") is not None:
            raise ValueError("keep_last_n only applies to the final fit")
        self._design = polars_design.prepare(**params, validation_gap=self._gap)
        model = self._design.fit(origin, retain=retain, keep_last_n=keep_last_n)
        self.schema = schema
        return model

    def at(self, origin: int, previous: PolarsFitted | None) -> PolarsFitted:
        """Retain the original design and vocabulary between refits."""
        if previous is None or self._design is None:
            return self.fit(origin, retain=False)
        return self._design.at(origin, previous)
