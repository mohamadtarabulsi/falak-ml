# SPDX-License-Identifier: SUL-1.0
"""Lets an assistant such as Claude run Falak on the user's own computer.

falak-ml serve starts the server. The assistant sees a few tools, each of them
limited to the folders that the user allowed. See docs/assistant.md.
"""

from falak_ml.assistant.access import Access

__all__ = ["Access"]
