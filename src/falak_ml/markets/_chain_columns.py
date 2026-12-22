# SPDX-License-Identifier: SUL-1.0
"""Finds the parts of an option contract in a table from any vendor."""

import numpy as np
import pandas as pd

from falak_ml.forecast import _column_roles
from falak_ml.forecast import _messy_text as text

# Words of a column name, the surest first. All words of an entry must occur.
_NAMES = {
    "contract": (
        "contract symbol",
        "option symbol",
        "occ symbol",
        "instrument name",
        "instrument",
        "contract",
        "symbol",
        "ticker",
    ),
    "strike": ("strike", "exercise price", "k"),
    "right": (
        "option type",
        "contract type",
        "call put",
        "put call",
        "cp flag",
        "cp",
        "right",
        "type",
        "side",
        "kind",
    ),
    "expiry": ("expiration", "expiry", "expires", "exdate", "maturity", "exp"),
    "days": ("dte", "days to", "days left"),
    "years": ("tte", "time to expiry", "t"),
    "bid": ("best bid price", "bid price", "best bid", "bid"),
    "ask": ("best ask price", "ask price", "best ask", "ask", "offer"),
    "last": ("mark price", "last price", "mid price", "last", "mid", "price"),
    "volume": ("volume", "vol"),
    "held": ("open interest", "openinterest", "oi"),
    "spot": (
        "underlying price",
        "underlying last",
        "underlying close",
        "stock price",
        "index price",
        "spot price",
        "spot",
        "s",
    ),
    "underlying": ("underlying symbol", "underlying", "root", "symbol"),
    "traded": ("last trade date", "last trade time", "last traded"),
    "moment": (
        "quote time",
        "quote datetime",
        "quote date",
        "timestamp",
        "datetime",
        "asof",
        "as of",
        "date",
        "time",
    ),
}
_NOT = {
    "bid": {"size", "iv"},
    "ask": {"size", "iv"},
    "volume": {"implied"},
    "moment": {"trade", "traded"},
    "last": {"trade", "size", "date", "time"},
    "underlying": {"price", "last", "close", "bid", "ask", "value"},
}
_RIGHTS = {"c": 1, "call": 1, "calls": 1, "p": -1, "put": -1, "puts": -1}
_OCC = r"(?:O:)?\s*([A-Z][A-Z0-9./]{0,5}?)\s*(\d{6})([CP])(\d{8})"
_CRYPTO = r"([A-Z]+(?:_USDC)?)-(\d{1,2}[A-Z]{3}\d{2})-(\d+(?:D\d+)?)-([CP])"
_CODED = ("underlying", "expiry", "right", "strike")


def _spaced(name: object) -> set[str]:
    """Reads openInterest, open_interest and OPEN INTEREST alike."""
    words = _column_roles.words(str(name))
    joined = "".join(words)
    whole = {"openinterest": "open interest", "underlyingprice": "price"}
    return {*words, *whole.get(joined, "").split()}


def _pick(frame: pd.DataFrame, part: str) -> str | None:
    """Returns the column whose name fits a part best."""
    columns = {name: _spaced(name) for name in frame}
    for wanted in _NAMES[part]:
        for name, words in columns.items():
            if set(wanted.split()) <= words and not words & _NOT.get(
                part, set()
            ):
                return name
    return None


def _from_code(codes: pd.Series) -> pd.DataFrame | None:
    """Reads the contract from a code such as SPY260116C00450000."""
    codes = codes.astype(str).str.strip().str.upper()
    parts = codes.str.fullmatch(_OCC)
    if parts.mean() > 0.9:
        found = codes.str.extract(_OCC)
        found.columns = ["underlying", "expiry", "right", "strike"]
        found["expiry"] = pd.to_datetime(
            found["expiry"], format="%y%m%d", errors="coerce"
        )
        found["strike"] = pd.to_numeric(found["strike"]) / 1000
        return found
    if codes.str.fullmatch(_CRYPTO).mean() > 0.9:
        found = codes.str.extract(_CRYPTO)
        found.columns = ["underlying", "expiry", "strike", "right"]
        found["expiry"] = pd.to_datetime(
            found["expiry"], format="%d%b%y", errors="coerce"
        ) + pd.Timedelta(hours=8)
        strike = found["strike"].str.replace("D", ".")
        found["strike"] = pd.to_numeric(strike)
        # Prices of these contracts are parts of a coin.
        found["in_coins"] = ~found["underlying"].str.endswith("_USDC")
        return found
    return None


def _moments(values: pd.Series) -> pd.Series:
    """Reads dates, also 20261218 and seconds since 1970."""
    if pd.api.types.is_numeric_dtype(values):
        filled = values.dropna()
        if len(filled) and filled.between(1.9e7, 2.2e7).all():
            values = values.astype("Int64").astype("string")
            return pd.to_datetime(values, format="%Y%m%d", errors="coerce")
        unit = "ms" if len(filled) and filled.median() > 1e11 else "s"
        return pd.to_datetime(values, unit=unit, errors="coerce")
    found = pd.to_datetime(
        values, errors="coerce", format="mixed", dayfirst=text.day_first(values)
    )
    if found.dt.tz is not None:
        found = found.dt.tz_convert("America/New_York").dt.tz_localize(None)
    return found


def _numbers(values: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(values):
        return values.astype(float)
    return text.numbers(values)[0].astype(float)


def names(frame: pd.DataFrame) -> dict[str, str]:
    """Maps the parts of a contract to columns, without using one twice."""
    found, used = {}, set()
    order = dict.fromkeys(("contract", "spot", "underlying", *_NAMES))
    for part in order:
        free = frame.drop(columns=[name for name in used if name in frame])
        name = _pick(free, part)
        if name is None:
            continue
        if part == "contract" and _from_code(frame[name]) is None:
            continue
        found[part] = name
        used.add(name)
    return found


def recognized(frame: pd.DataFrame) -> bool:
    """Tells whether a table is surely an option chain."""
    found = names(frame)
    priced = {"bid", "ask"} <= found.keys() or "last" in found
    if not priced or len(frame) < 2:
        return False
    if "contract" in found:
        return True
    if not {"strike", "right"} <= found.keys():
        return False
    if not {"expiry", "days", "years"} & found.keys():
        return False
    kinds = frame[found["right"]].dropna().astype(str).str.strip().str.lower()
    return bool(len(kinds)) and set(kinds) <= _RIGHTS.keys()


def _time_left(
    frame: pd.DataFrame, found: dict[str, str], chain: pd.DataFrame, on
) -> pd.DataFrame:
    """Adds when each quote was made and the years until expiry."""
    if on is not None:
        chain["moment"] = pd.Timestamp(on)
    elif "moment" in found:
        chain["moment"] = _moments(frame[found["moment"]])
    elif "traded" in found:
        # Each contract traded at its own time, and the last one is now.
        chain["moment"] = _moments(frame[found["traded"]]).max()
    if "expiry" in chain:
        if "moment" not in chain or chain["moment"].isna().all():
            raise ValueError(
                "The table doesn't say when the prices were quoted. Add a date "
                "with --on 2026-12-18, or on= in Python"
            )
        # Contracts end with the session if only the day is known.
        ends = chain["expiry"]
        whole = ends.eq(ends.dt.normalize())
        ends = ends.where(~whole, ends + pd.Timedelta(hours=16))
        seconds = (ends - chain["moment"]).dt.total_seconds()
        day_only = chain["moment"].eq(chain["moment"].dt.normalize())
        seconds = seconds.where(~day_only, seconds - 16 * 3600)
        chain["years"] = seconds / (365 * 24 * 3600)
    elif "days" in found:
        chain["years"] = _numbers(frame[found["days"]]) / 365
    else:
        chain["years"] = _numbers(frame[found["years"]])
    return chain


def _terms(frame: pd.DataFrame, found: dict[str, str]) -> pd.DataFrame:
    """Reads what each contract is about, from its code or from columns."""
    chain = pd.DataFrame(index=frame.index)
    if "contract" in found:
        chain = _from_code(frame[found["contract"]])
    readers = {
        "strike": _numbers,
        "expiry": _moments,
        "right": lambda values: values,
        "underlying": lambda values: values.astype(str),
    }
    for part, reader in readers.items():
        if part in found and part not in chain:
            chain[part] = reader(frame[found[part]])
    missing = [part for part in ("strike", "right") if part not in chain]
    if not {"expiry", "days", "years"} & {*found, *chain}:
        missing.append("expiry")
    if missing:
        named = ", ".join(missing)
        raise ValueError(f"The table has no column for: {named}")
    kinds = chain.pop("right").astype(str).str.strip().str.lower()
    chain["side"] = kinds.map(_RIGHTS).astype(float)
    if "underlying" not in chain:
        chain["underlying"] = ""
    return chain


def read(frame: pd.DataFrame, on=None) -> pd.DataFrame:
    """Returns one row per contract with its terms and quotes.

    The attribute shares says how many units a contract usually covers.

    Args:
        frame: Table of any vendor.
        on: Date of the quotes if the table has none.

    Raises:
        ValueError: If a part is missing or can't be read.
    """
    found = names(frame)
    chain = _terms(frame, found)
    for part in ("bid", "ask", "last", "volume", "held", "spot"):
        if part in found:
            chain[part] = _numbers(frame[found[part]])
    if not {"bid", "ask"} <= set(chain) and "last" not in chain:
        raise ValueError("The table has no bid and ask, and no last price")
    chain = _time_left(frame, found, chain, on)
    coins = chain.pop("in_coins") if "in_coins" in chain else None
    if coins is not None and coins.any():
        chain = _in_dollars(chain)
    chain.attrs["shares"] = 100 if coins is None else 1
    return chain


def _in_dollars(chain: pd.DataFrame) -> pd.DataFrame:
    """Turns prices in coins into dollars."""
    if "spot" not in chain:
        raise ValueError(
            "These prices are parts of a coin. Add a column underlying_price"
        )
    for part in ("bid", "ask", "last"):
        if part in chain:
            chain[part] *= chain["spot"]
    return chain


def price(chain: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Returns the price to value each contract with and what is wrong."""
    wrong = pd.Series("", index=chain.index)
    if not {"bid", "ask"} <= set(chain):
        found = chain["last"]
        return found, wrong.mask(~found.gt(0), "no price")
    bid, ask = chain["bid"], chain["ask"]
    wrong = wrong.mask(~ask.gt(0), "nobody sells")
    wrong = wrong.mask(ask.gt(0) & ~bid.gt(0), "nobody buys")
    wrong = wrong.mask(bid.gt(ask) & ask.gt(0), "bid above ask")
    middle = (bid + ask) / 2
    return middle.where(wrong.eq(""), np.nan), wrong
