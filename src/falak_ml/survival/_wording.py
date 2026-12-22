# SPDX-License-Identifier: SUL-1.0
"""Writes times and numbers the way people say them."""

import dataclasses


def write(value: float) -> str:
    """Writes a number without needless digits."""
    return f"{value:,.0f}" if abs(value) >= 100 else f"{value:.3g}"


@dataclasses.dataclass(frozen=True)
class Words:
    """Names what is predicted and the unit of time.

    Attributes:
        event: What the user calls the event.
        unit: Unit such as days, or the name of the duration column.
        plain: Whether the unit can follow a number, as in 12 months.
    """

    event: str
    unit: str
    plain: bool

    def time(self, value: float) -> str:
        """Writes a time with its unit."""
        number = write(value)
        return (
            f"{number} {self.unit}" if self.plain else f"{self.unit} {number}"
        )


def sentence(words: Words, typical: float, later_than: float) -> str:
    """Says when it typically happens, or what is known about it."""
    if typical >= 0:
        return f"about {words.time(typical)}"
    if later_than > 0:
        return f"later than {words.time(later_than)}"
    return "ran longer than any row" if later_than == 0 else "has happened"
