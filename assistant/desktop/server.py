# SPDX-License-Identifier: SUL-1.0
"""Starts Falak ML for Claude Desktop with the folders that the user chose."""

import sys

from falak_ml.assistant import access
from falak_ml.assistant import server

if __name__ == "__main__":
    try:
        server.serve(access.Access(sys.argv[1:]))
    except ValueError as error:
        sys.exit(str(error))
