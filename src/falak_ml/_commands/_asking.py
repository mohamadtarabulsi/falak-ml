# SPDX-License-Identifier: SUL-1.0
"""A question that a file can answer, and the command that answers it."""

import dataclasses


@dataclasses.dataclass(frozen=True)
class Blank:
    """Part of a command that the user can change or has to fill in.

    Attributes:
        prompt: What to ask.
        kind: column, file, text or names. Names are several of the options.
        default: Answer if the user presses Enter, or nothing.
        options: Possible names. For a column, those of the table.
        likely: Best guesses, which the user can pick by number.
    """

    prompt: str
    kind: str = "column"
    default: str = ""
    options: tuple[str, ...] = ()
    likely: tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True)
class Question:
    """Something the table can answer.

    Attributes:
        text: The question in the user's words.
        command: Arguments of the program, with a Blank for each unknown.
        why: What in the table led to the question.
    """

    text: str
    command: tuple[str | Blank, ...]
    why: str = ""

    @property
    def ready(self) -> bool:
        """Says whether nothing is left to ask."""
        return all(
            isinstance(part, str) or part.default for part in self.command
        )
