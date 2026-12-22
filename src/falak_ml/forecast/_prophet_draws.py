# SPDX-License-Identifier: SUL-1.0
"""Draw Prophet trajectories without reseeding the host process."""

import importlib
import io
import json
import pathlib
import subprocess
import sys

import numpy as np
import pandas as pd


def draw(fits: list, seed: int) -> np.ndarray:
    """Pass fitted Prophet models and future values to one isolated worker."""
    serializer = importlib.import_module("prophet.serialize")
    rows = []
    for model, frame in fits:
        # Avoid timestamp units inferred from epoch magnitude and avoid
        # rounding the numeric regressors through DataFrame.to_json.
        fields = frame.drop(columns="ds").to_dict(orient="list")
        fields["ds"] = [date.isoformat() for date in frame.ds]
        rows.append([serializer.model_to_json(model), fields])
    payload = json.dumps([seed, rows], allow_nan=False).encode()
    # Launch the installed file, independent of cwd or the caller's main
    # module (including notebooks). -P avoids adding the script directory.
    result = subprocess.run(
        [sys.executable, "-P", str(pathlib.Path(__file__).resolve())],
        input=payload,
        capture_output=True,
        check=False,
    )
    if result.returncode:
        error = result.stderr.decode(errors="replace").strip().splitlines()
        reason = error[-1] if error else f"exit status {result.returncode}"
        raise RuntimeError(f"Prophet simulation failed: {reason}")
    return np.load(io.BytesIO(result.stdout), allow_pickle=False)


def _main() -> None:
    """Run predictive_samples in a fresh process with a private RNG stream."""
    serializer = importlib.import_module("prophet.serialize")
    seed, rows = json.loads(sys.stdin.buffer.read())
    np.random.seed(seed)
    draws = []
    for value, fields in rows:
        model = serializer.model_from_json(value)
        fields["ds"] = pd.to_datetime(fields["ds"], format="ISO8601")
        future = pd.DataFrame(fields)
        draws.append(model.predictive_samples(future)["yhat"])
    output = io.BytesIO()
    np.save(output, np.stack(draws), allow_pickle=False)
    sys.stdout.buffer.write(output.getbuffer())


if __name__ == "__main__":
    _main()
