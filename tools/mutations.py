# SPDX-License-Identifier: SUL-1.0
"""Checks whether focused tests catch known, plausible implementation errors.

Run with the project's test dependencies. Each change affects a private copy
of the source tree. A skipped test, import error or crash fails this check.
"""

import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as etree

_ROOT = pathlib.Path(__file__).resolve().parents[1]
_PACKAGE = "falak_ml"
# Each replacement must match exactly once. Keep one specific test per change.
_MUTATIONS = (
    (
        "cv/intervals.py",
        "bisect.bisect_right(self._left, end + self._bands.purge)",
        "bisect.bisect_left(self._left, end + self._bands.purge)",
        "cv/test_purged_kfold.py::"
        "test_touching_labels_are_purged_on_both_sides",
    ),
    (
        "cv/sample_weights.py",
        "share = (instant - previous).total_seconds() / len(active)",
        "share = (instant - previous).total_seconds()",
        "cv/test_sample_weights.py::"
        "test_inverse_concurrency_integrates_over_realized_duration",
    ),
    (
        "cv/sample_weights.py",
        "0.5 ** ((latest - time) / half_life)",
        "0.5 ** ((time - latest) / half_life)",
        "cv/test_sample_weights.py::"
        "test_half_life_uses_latest_decision_even_when_unsorted",
    ),
    (
        "calibration/blend.py",
        "dispersion - (len(groups) - 1) * sampling",
        "dispersion + (len(groups) - 1) * sampling",
        "calibration/test_blend.py::"
        "test_sampling_noise_is_removed_before_shrinkage",
    ),
    (
        "conformal/online_aci.py",
        "error = coverage - self.target_coverage",
        "error = self.target_coverage - coverage",
        "conformal/test_aci.py::" "test_integral_feedback",
    ),
)


def _run(directory: pathlib.Path, tests: list[str], *, mutated: bool) -> None:
    """Checks the exact set of outcomes reported by a fresh pytest process."""
    # Import from the working directory, even with a wheel already installed.
    report = directory / "results.xml"
    report.unlink(missing_ok=True)
    command = [
        sys.executable,
        "-B",
        "-m",
        "pytest",
        "-q",
        "-p",
        "no:cacheprovider",
        "--import-mode=importlib",
        f"--junitxml={report}",
        *(str(_ROOT / "tests" / test) for test in tests),
    ]
    result = subprocess.run(
        command,
        cwd=directory,
        env=dict(
            os.environ,
            PYTHONPATH=str(directory),
            PYTEST_ADDOPTS="",
            PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
        ),
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    cases = (
        etree.parse(report).findall(".//testcase") if report.exists() else []
    )
    failures = [item for case in cases for item in case.findall("failure")]
    valid = (
        result.returncode == int(mutated)
        and sorted(case.get("name") for case in cases)
        == sorted(test.split("::")[-1] for test in tests)
        and all(
            case.find("error") is None and case.find("skipped") is None
            for case in cases
        )
        and len(failures) == int(mutated)
        and all(
            (item.text or "").rstrip().endswith(": AssertionError")
            for item in failures
        )
    )
    if not valid:
        expected = "an assertion failure" if mutated else "a clean baseline"
        raise RuntimeError(
            f"Expected {expected} for {tests}.\n"
            f"{result.stdout}\n{result.stderr}"
        )


def main() -> None:
    """Verifies the baseline and runs each source mutation in isolation."""
    with tempfile.TemporaryDirectory() as scratch:
        directory = pathlib.Path(scratch)
        package = shutil.copytree(
            _ROOT / "src" / _PACKAGE,
            directory / _PACKAGE,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
        _run(directory, [test for *_, test in _MUTATIONS], mutated=False)
        for module, old, new, test in _MUTATIONS:
            path = package / module
            source = path.read_text(encoding="utf-8")
            if source.count(old) != 1:
                raise RuntimeError(
                    f"Expected one occurrence of {old!r} in {module}"
                )
            path.write_text(source.replace(old, new), encoding="utf-8")
            _run(directory, [test], mutated=True)
            path.write_text(source, encoding="utf-8")
            print(f"{module} mutation caught by {test}")
    print(f"All {len(_MUTATIONS)} mutations caught by assertions.")


if __name__ == "__main__":
    main()
