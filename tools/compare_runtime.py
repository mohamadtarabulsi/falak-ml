# SPDX-License-Identifier: SUL-1.0
"""Compare the current benchmark against a trusted local release tag.

Run from a checkout with tags fetched. Both versions run the working tree's
benchmark and input fixtures in the same environment. Only package code changes.
"""

import argparse
import io
import os
import pathlib
import re
import statistics
import subprocess
import sys
import tempfile
import zipfile

_ROOT = pathlib.Path(__file__).resolve().parents[1]
_PACKAGE = "falak_ml"
_WARNING_PERCENT = 20.0
_TIMING = re.compile(r"(.+), median (\d+\.\d+) s, limit \d+\.\d+ s")


def _measure(source: pathlib.Path) -> dict[str, float]:
    """Run all correctness and absolute time checks in a fresh interpreter."""
    if not (source / _PACKAGE / "__init__.py").is_file():
        raise SystemExit(f"Missing package in {source}")
    result = subprocess.run(
        [sys.executable, str(_ROOT / "benchmarks" / "performance.py")],
        cwd=_ROOT,
        env={
            **os.environ,
            "PYTHONPATH": str(source),
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
        },
        check=True,
        text=True,
        stdout=subprocess.PIPE,
    )
    timings = {}
    for line in result.stdout.splitlines():
        match = _TIMING.fullmatch(line)
        if not match or match[1] in timings or float(match[2]) <= 0:
            raise SystemExit(f"Invalid or repeated benchmark result {line!r}")
        timings[match[1]] = float(match[2])
    if not timings:
        raise SystemExit("The benchmark reported no timings")
    return timings


def _compare(tag: str, baseline: pathlib.Path) -> None:
    """Alternate run order to reduce bias from warm caches or CPU throttling."""
    previous = []
    current = []
    for trial in range(4):
        runs = [(previous, baseline), (current, _ROOT / "src")]
        if trial % 2:
            runs.reverse()
        for samples, source in runs:
            samples.append(_measure(source))
    if any(row.keys() != previous[0].keys() for row in previous + current):
        raise SystemExit("Benchmark workloads differ between runs")
    print(f"## Runtime compared with {tag}\n")
    print(
        "Each time is the median of four runs on the same runner. "
        "Each run measures five trials after a warm-up.\n"
    )
    print(f"| Workload | {tag} (s) | Current (s) | Change |")
    print("| --- | ---: | ---: | ---: |")
    for label in previous[0]:
        before = statistics.median(row[label] for row in previous)
        after = statistics.median(row[label] for row in current)
        change = 100 * (after / before - 1)
        flag = ""
        if change > _WARNING_PERCENT:
            flag = " **Review**"
            print(
                f"::warning::Runtime increased by {change:.1f}% for {label}",
                file=sys.stderr,
            )
        print(
            f"| {label} | {before:.6f} | {after:.6f} | {change:+.1f}%{flag} |"
        )
    print(
        f"\nIncreases above {_WARNING_PERCENT:g}% warrant a rerun. "
        "Shared runners can be noisy. Absolute time limits still apply."
    )


def main() -> None:
    """Extract only the baseline package and keep the workload fixed."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag", help="Trusted release tag, e.g. v0.6.0")
    tag = parser.parse_args().tag
    if not re.fullmatch(r"v[0-9]+\.[0-9]+\.[0-9]+", tag):
        parser.error("Expected a release tag of the form vX.Y.Z")
    archive = subprocess.run(
        ["git", "archive", "--format=zip", f"refs/tags/{tag}", "src"],
        cwd=_ROOT,
        check=True,
        stdout=subprocess.PIPE,
    )
    with tempfile.TemporaryDirectory() as directory:
        with zipfile.ZipFile(io.BytesIO(archive.stdout)) as snapshot:
            snapshot.extractall(directory)
        _compare(tag, pathlib.Path(directory) / "src")


if __name__ == "__main__":
    main()
