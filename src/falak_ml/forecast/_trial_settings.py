# SPDX-License-Identifier: SUL-1.0
"""Describe any model's settings so equal choices count as one trial."""

from collections import abc
import dataclasses
import datetime
import decimal
import enum
import functools
import hashlib
import math
import numbers
import pathlib
import types

import numpy as np
import pandas as pd

from falak_ml import _fingerprint

_DEPTH = 12
_CALLABLES = (
    functools.partial,
    types.MethodType,
    types.FunctionType,
    types.BuiltinFunctionType,
    np.ufunc,
)


def _name(value):
    """Names a class or function without its memory address."""
    module = getattr(value, "__module__", None) or ""
    name = getattr(value, "__qualname__", None) or type(value).__qualname__
    return f"{module}.{name}"


def _code(code):
    """Summarizes the instructions of a function, ignoring its location."""
    constants = [
        _code(item) if isinstance(item, types.CodeType) else repr(item)
        for item in code.co_consts
    ]
    body = [code.co_code.hex(), list(code.co_names), constants]
    return _fingerprint.digest(body)


def _function(value, seen):
    """Reads what a function captured, plus the code of the user's own."""
    result = {"function": _name(value)}
    if not result["function"].startswith("falak_ml."):
        result["code"] = _code(value.__code__)
    captured = {}
    for name, cell in zip(
        value.__code__.co_freevars, value.__closure__ or (), strict=True
    ):
        try:
            captured[name] = _walk(cell.cell_contents, seen)
        except ValueError:
            captured[name] = "empty"
    for key, items in (
        ("captured", captured),
        ("defaults", _walk(value.__defaults__, seen)),
        ("keywords", _walk(value.__kwdefaults__, seen)),
    ):
        if items:
            result[key] = items
    return result


def _array(values):
    values = np.asarray(values)
    if values.dtype == object:
        return _fingerprint.digest([repr(item) for item in values.ravel()])
    raw = np.ascontiguousarray(values)
    header = f"{raw.dtype.str}{raw.shape}".encode()
    return hashlib.sha256(header + raw.tobytes()).hexdigest()


def _scalar(value):
    """Writes simple values, or returns None for anything larger."""
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value))
    if isinstance(value, numbers.Real):
        number = float(value)
        whole = math.isfinite(number) and number == int(number)
        return int(number) if whole else repr(number)
    if isinstance(value, (str, bytes, pathlib.PurePath)):
        return str(value)
    if isinstance(value, enum.Enum):
        return f"{_name(type(value))}.{value.name}"
    if isinstance(value, type):
        return _name(value)
    if isinstance(
        value,
        (
            datetime.date,
            datetime.timedelta,
            np.datetime64,
            np.timedelta64,
            decimal.Decimal,
            complex,
            range,
            slice,
            pd.offsets.BaseOffset,
        ),
    ):
        return repr(value)
    return None


def _parts(value, seen):
    """Lists the constructor settings or fields of an object."""
    if dataclasses.is_dataclass(value):
        fields = {
            field.name: getattr(value, field.name)
            for field in dataclasses.fields(value)
        }
    elif callable(getattr(value, "get_params", None)):
        fields = value.get_params(deep=False)
    else:
        fields = dict(getattr(value, "__dict__", {}))
        for owner in type(value).__mro__:
            slots = getattr(owner, "__slots__", ())
            for name in (slots,) if isinstance(slots, str) else slots:
                if hasattr(value, name):
                    fields[name] = getattr(value, name)
    return {"type": _name(type(value)), "settings": _walk(fields, seen)}


def _items(value, seen):
    """Lists the entries of a container, sorted where it has no order."""
    if isinstance(value, abc.Mapping):
        items = [
            [_walk(key, seen), _walk(item, seen)] for key, item in value.items()
        ]
        return sorted(items, key=repr)
    items = [_walk(item, seen) for item in value]
    return (
        items if isinstance(value, (list, tuple)) else sorted(items, key=repr)
    )


def _callable(value, seen):
    """Names something to call, with any arguments it already holds."""
    if isinstance(value, functools.partial):
        return {
            "partial": _walk(value.func, seen),
            "args": _walk(value.args, seen),
            "keywords": _walk(value.keywords, seen),
        }
    if isinstance(value, types.MethodType):
        return [_name(value), _walk(value.__self__, seen)]
    if isinstance(value, types.FunctionType):
        return _function(value, seen)
    return _name(value)


def _walk(value, seen):
    """Converts nested settings to plain values that hash the same way."""
    if value is None:
        return None
    plain = _scalar(value)
    if plain is not None:
        return plain
    if id(value) in seen or len(seen) > _DEPTH:
        return f"nested {_name(type(value))}"
    seen = (*seen, id(value))
    if isinstance(value, (abc.Mapping, set, frozenset, list, tuple)):
        return _items(value, seen)
    if isinstance(value, _CALLABLES):
        return _callable(value, seen)
    if isinstance(value, (pd.DataFrame, pd.Series, pd.Index)):
        return frame(value)
    if isinstance(value, np.ndarray):
        return _array(value)
    return _parts(value, seen)


def describe(value) -> object:
    """Returns JSON-ready settings of a model, function or container."""
    return _walk(value, ())


def kinds(data: pd.DataFrame) -> tuple[str, ...]:
    """Names column types so that text has one name in every pandas version."""
    return tuple(
        "object" if kind == "str" else str(kind) for kind in data.dtypes
    )


def frame(data) -> str:
    """Hashes the values, labels and types of a pandas object."""
    if isinstance(data, pd.Index):
        data = data.to_frame(index=False)
    table = data.to_frame(0) if data.ndim == 1 else data.copy(deep=False)
    for place, kind in enumerate(table.dtypes):
        if kind.kind in "mM":
            # The unit of dates depends on where they came from.
            table.isetitem(place, table.iloc[:, place].dt.as_unit("ns"))
    values = table[0] if data.ndim == 1 else table
    hashes = pd.util.hash_pandas_object(values, index=False).to_numpy()
    names = [
        [str(name), kind] for name, kind in zip(table.columns, kinds(table))
    ]
    return _fingerprint.digest([names, _array(hashes)])
