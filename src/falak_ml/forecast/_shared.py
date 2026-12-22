# SPDX-License-Identifier: SUL-1.0
"""Carry one value per row in DataFrame.attrs without copying it."""


class Shared(tuple):
    """A tuple of immutable items that every copy of a frame can share.

    Pandas deep-copies attrs whenever it selects a column. Copying one
    timestamp per row that often can take longer than fitting the model.
    """

    __slots__ = ()

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self
