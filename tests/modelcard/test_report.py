# SPDX-License-Identifier: SUL-1.0
"""Check saved values, withheld outcomes and formatting in both card formats."""

import json
import pathlib
import subprocess
import sys

import pytest

from falak_ml import modelcard

_FIXTURE = pathlib.Path(__file__).parents[2] / "examples" / "fixture_run"
_MANIFEST = "manifest.json"
_WALK_FORWARD = "walk_forward_report.json"
_LOCKBOX = "lockbox_report.json"


def _save(run_dir: pathlib.Path, name: str, fields: dict[str, object]) -> None:
    (run_dir / name).write_text(json.dumps(fields), encoding="utf-8")


def test_synthetic_fixture(tmp_path: pathlib.Path) -> None:
    """Check the fixture renders verbatim in both file formats.

    Args:
        tmp_path: Temporary destination directory.
    """
    for extension in ("md", "html"):
        destination = tmp_path / f"card.{extension}"
        modelcard.write_report(_FIXTURE, destination)
        document = destination.read_text(encoding="utf-8")
        assert document == modelcard.render_report(
            _FIXTURE, output_format=extension
        )
        assert document.endswith("\n")
        assert "Constant coin predictor" in document
        assert "0.2500" in document
        assert "false" in document
        assert "true" in document
        assert "Candidate comparison" in document
        assert str(_FIXTURE) not in document
        assert "None" not in document
        assert "null" not in document
    markdown = modelcard.render_report(_FIXTURE)
    assert "| Deflated Sharpe ratio |  |" in markdown
    assert "| Trades | 0 |" in markdown
    assert "| Independent reviewer |  |" in markdown
    assert markdown.count("| Net profit or loss (USD) | 0.00 |") == 2


def test_missing_inputs(tmp_path: pathlib.Path) -> None:
    """List missing sections once when no records exist.

    Args:
        tmp_path: Empty run directory.
    """
    markdown = modelcard.render_report(tmp_path)
    assert markdown.count("## Not recorded in this run") == 1
    assert markdown.count("\n## ") == 1
    assert markdown.count("\n- ") == 8
    assert "- Reserved window" in markdown
    assert "Review and ongoing monitoring" in markdown
    assert "|" not in markdown
    html = modelcard.render_report(tmp_path, output_format="html")
    assert html.count("<h2>Not recorded in this run</h2>") == 1
    assert html.count("<h2>") == 1
    assert html.count("<li>") == 8
    assert "<table>" not in html
    # A wrong folder needs a sentence, not only its name.
    with pytest.raises(
        NotADirectoryError, match="No run folder at .*missing.*manifest.json"
    ):
        modelcard.render_report(tmp_path / "missing")


def test_values_do_not_imply_verdicts(tmp_path: pathlib.Path) -> None:
    """Leave a decision blank even with passing scores and thresholds.

    Args:
        tmp_path: Temporary run directory.
    """
    _save(tmp_path, _MANIFEST, {"steps": {"Holdout": {"detail": "checked"}}})
    (tmp_path / _WALK_FORWARD).write_text(
        '{"validation": {"dsr": 9.98e-1, "dsr_threshold": 0.90,'
        ' "pbo": 0, "pbo_threshold": 0.10}}',
        encoding="utf-8",
    )
    markdown = modelcard.render_report(tmp_path)
    assert "| Holdout |  | checked |" in markdown
    assert "| Deflated Sharpe ratio | 9.98e-1 |" in markdown
    assert "| Probability of backtest overfitting | 0 |" in markdown
    assert "| Overfitting check passed |  |" in markdown
    assert "| Combined check passed |  |" in markdown
    assert "true" not in markdown
    assert "false" not in markdown


def test_ungated_net_aggregates(tmp_path: pathlib.Path) -> None:
    """Keep available diagnostics without exposing individual trades.

    Args:
        tmp_path: Temporary run directory.
    """
    _save(
        tmp_path,
        _WALK_FORWARD,
        {
            "oos_brier_aggregated": 0.25,
            "portfolio_simulation": {
                "gross_pnl_usd": "777",
                "total_trading_costs_usd": "42",
                "trades": [{"symbol": "EXCLUDED"}],
            },
        },
    )
    markdown = modelcard.render_report(tmp_path)
    assert "| Brier score | 0.25 |" in markdown
    assert "| Trading costs (USD) | 42 |" in markdown
    assert "| Net profit or loss (USD) |  |" in markdown
    assert "EXCLUDED" not in markdown
    assert "777" not in markdown


@pytest.mark.parametrize(
    "reservation",
    (
        {},
        {"applied": False, "look_count": 1},
        {"applied": True, "look_count": 0},
        {"applied": True, "look_count": None},
        {"look_count": 1},
    ),
)
def test_reserved_results_unread(
    tmp_path: pathlib.Path, reservation: dict[str, object]
) -> None:
    """Never open outcome files without explicit evidence of a look.

    Args:
        tmp_path: Temporary run directory.
        reservation: Stored reservation metadata.
    """
    _save(tmp_path, _MANIFEST, {"lockbox": reservation})
    # Invalid JSON exposes an accidental read even if the output is blank.
    (tmp_path / _LOCKBOX).write_text("invalid JSON", encoding="utf-8")
    markdown = modelcard.render_report(tmp_path)
    html = modelcard.render_report(tmp_path, output_format="html")
    assert "- Reserved window outcomes" not in markdown
    assert "<li>Reserved window outcomes</li>" not in html
    if reservation:
        assert "| Reserved window outcomes | Withheld |" in markdown
        assert "<td>Reserved window outcomes</td><td>Withheld</td>" in html
    assert "Net profit or loss" not in markdown
    if reservation.get("look_count") is None:
        assert "| Recorded looks | 0 |" not in markdown


def test_run_identity(tmp_path: pathlib.Path) -> None:
    """Reject mixed walk-forward or reserved results.

    Args:
        tmp_path: Temporary run directory.
    """
    _save(
        tmp_path,
        _MANIFEST,
        {"run_id": "first", "lockbox": {"applied": True, "look_count": 1}},
    )
    for name in (_LOCKBOX, _WALK_FORWARD):
        _save(tmp_path, name, {"run_id": "second"})
        with pytest.raises(ValueError, match="different runs"):
            modelcard.render_report(tmp_path)
        (tmp_path / name).unlink()


@pytest.mark.parametrize(
    "record",
    (
        "not JSON",
        "[]",
        '{"model": "first", "model": "second"}',
        '{"version": NaN}',
        '{"run_id": " "}',
        '{"steps": []}',
        '{"steps": {"check": "passed"}}',
        '{"model": {"name": "unknown"}}',
        '{"lockbox": {"applied": "false"}}',
        '{"lockbox": {"look_count": -1}}',
        '{"lockbox": {"look_count": true}}',
    ),
)
def test_malformed_manifest(tmp_path: pathlib.Path, record: str) -> None:
    """Reject malformed evidence before changing an existing report.

    Args:
        tmp_path: Temporary run directory.
        record: Malformed JSON record or unsupported field structure.
    """
    (tmp_path / _MANIFEST).write_text(record, encoding="utf-8")
    output = tmp_path / "card.md"
    output.write_text("saved", encoding="utf-8")
    with pytest.raises(ValueError):
        modelcard.write_report(tmp_path, output)
    assert output.read_text(encoding="utf-8") == "saved"


def test_invalid_destination(tmp_path: pathlib.Path) -> None:
    """Reject a filename that could overwrite an input record.

    Args:
        tmp_path: Temporary run directory.
    """
    destination = tmp_path / _MANIFEST
    with pytest.raises(ValueError, match="output_format"):
        modelcard.write_report(tmp_path, destination)
    assert not destination.exists()


def test_escape(tmp_path: pathlib.Path) -> None:
    """Prevent model text from becoming active HTML or Markdown markup.

    Args:
        tmp_path: Temporary run directory.
    """
    model = "<script>&\n[name](bad) | *x*"
    _save(tmp_path, _MANIFEST, {"model": model})
    markdown = modelcard.render_report(tmp_path)
    assert r"\[name\](bad) \| \*x\*" in markdown
    html = modelcard.render_report(tmp_path, output_format="html")
    assert "[name](bad) | *x*" in html
    for document in (markdown, html):
        assert "<script>" not in document
        assert "&lt;script&gt;&amp;<br>" in document


def test_slices_and_costs(tmp_path: pathlib.Path) -> None:
    """Display cost and group data in their recorded order and units.

    Args:
        tmp_path: Temporary run directory.
    """
    _save(
        tmp_path,
        _WALK_FORWARD,
        {
            "portfolio_simulation": {
                "sliced_tearsheet": {
                    "per_regime": [
                        {"slice_key": "dry", "net_pnl_usd": -2},
                        {"slice_key": "cold", "net_pnl_usd": 0},
                    ]
                }
            },
            "cost_stress_grid": {"rows": [{"multiplier": 3, "win_rate": 0.4}]},
        },
    )
    markdown = modelcard.render_report(tmp_path)
    assert "| 3 |  |  |  | 0.4 |" in markdown
    assert markdown.index("| dry |  | -2 |") < markdown.index("| cold |  | 0 |")
    _save(tmp_path, _WALK_FORWARD, {"cost_stress_grid": {"rows": {}}})
    with pytest.raises(ValueError, match="array"):
        modelcard.render_report(tmp_path)


def test_analytics_require_success_status(tmp_path: pathlib.Path) -> None:
    """Hide partial estimates from unsuccessful analyses.

    Args:
        tmp_path: Temporary run directory.
    """
    for status in ("unavailable", "ok"):
        _save(
            tmp_path,
            _WALK_FORWARD,
            {
                "factor_alpha_report": {
                    "status": status,
                    "loadings": [{"factor": "synthetic", "beta": "0.33"}],
                },
                "equity_curve_bootstrap": {
                    "status": status,
                    "drawdown_pct_quantiles": {"p50": "0.22"},
                },
                "capacity_note": {
                    "status": status,
                    "top_bindings": [{"symbol": "TEST", "binding_usd": "99"}],
                },
            },
        )
        markdown = modelcard.render_report(tmp_path)
        assert markdown.count(f"| Status | {status} |") == 3
        for row in ("| synthetic | 0.33 |", "| p50 | 0.22 |", "| TEST | 99 |"):
            assert (row in markdown) == (status == "ok")


def test_command_line(tmp_path: pathlib.Path) -> None:
    """Check the installed module's command with the synthetic fixture.

    Args:
        tmp_path: Temporary destination directory.
    """
    command = (sys.executable, "-m", "falak_ml.modelcard", str(_FIXTURE))
    output = tmp_path / "example.html"
    subprocess.run((*command, str(output)), check=True)
    assert output.read_text(encoding="utf-8") == modelcard.render_report(
        _FIXTURE, output_format="html"
    )
    failure = subprocess.run(
        (*command, "invalid.format"),
        capture_output=True,
        check=False,
        text=True,
    )
    assert failure.returncode == 2
    assert "output_format" in failure.stderr


def test_unrecorded_metrics(tmp_path: pathlib.Path) -> None:
    """Keep zero and false values while grouping empty measurements at the end.

    Args:
        tmp_path: Temporary run directory.
    """
    _save(
        tmp_path,
        _WALK_FORWARD,
        {
            "oos_brier_aggregated": None,
            "validation": {"n_trials": 0, "selection_eligible": False},
            "walkforward_calibration_report": {"folds": [{}]},
        },
    )
    markdown = modelcard.render_report(tmp_path)
    tables, missing = markdown.split("## Not recorded in this run")
    assert "| Registered trials | 0 |" in tables
    assert "| Eligible for selection | false |" in tables
    assert "- Calibration by fold" in missing
    assert "- Out-of-sample diagnostics" in missing
    assert "Selection and overfitting checks" not in missing
