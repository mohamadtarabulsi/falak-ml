# SPDX-License-Identifier: SUL-1.0
"""Rebuild Falak's offline projection weights from generated series."""

import json
import pathlib

import numpy as np

_OUTPUT = pathlib.Path(__file__).resolve().parents[1] / "src/falak_ml/forecast"
_WINDOWS = 65536


def _windows(rng: np.random.Generator, weekly: bool) -> np.ndarray:
    """Sample mixtures of trends, shocks, noise and periodic components."""
    time = np.arange(35)
    size = (_WINDOWS, 1)
    periods = rng.uniform(3, 32, size)
    fixed = rng.choice((4, 5, 7, 12, 14, 24), size=size)
    periods = np.where(rng.random(size) < 0.5, fixed, periods)
    if weekly:
        periods = np.where(rng.random(size) < 0.93, 7, periods)
    phase = rng.uniform(-np.pi, np.pi, size)
    angle = time * 2 * np.pi / periods + phase
    seasonal = rng.normal(size=size) * np.sin(angle)
    seasonal += rng.normal(scale=0.35, size=size) * np.cos(2 * angle)
    noise = rng.standard_normal(angle.shape) * rng.uniform(0, 0.4, size)
    shocks = rng.standard_normal(angle.shape) * rng.uniform(0, 0.18, size)
    trend = rng.normal(scale=0.06, size=size) * time
    return seasonal + noise + shocks.cumsum(axis=1) + trend


def main() -> None:
    """Learn seven direct forecast heads per variant from a fixed seed."""
    for variant in ("balanced", "weekly"):
        data = _windows(np.random.default_rng(710), variant == "weekly")
        context = data[:, :28]
        normalized = (data - context.mean(axis=1, keepdims=True)) / context.std(
            axis=1, keepdims=True
        )
        inputs, targets = normalized[:, :28], normalized[:, 28:]
        weights = np.linalg.solve(
            inputs.T @ inputs + 64 * np.eye(28), inputs.T @ targets
        )
        record = {
            "version": 1,
            "variant": variant,
            "windows": _WINDOWS,
            "weights": weights.round(10).tolist(),
        }
        path = _OUTPUT / f"{variant}.json"
        path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
