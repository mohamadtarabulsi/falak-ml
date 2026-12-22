# SPDX-License-Identifier: SUL-1.0
"""Build shared, ordered model card sections from explicitly selected fields."""

import dataclasses

from falak_ml.modelcard import _records

_MANIFEST = "manifest.json"
_WALK_FORWARD = "walk_forward_report.json"
_NET_FIELDS = (
    ("total_return_pct", "Total return (%)"),
    ("sharpe_ratio_annualized", "Annualized Sharpe ratio"),
    ("max_drawdown_pct", "Maximum drawdown (%)"),
    ("win_rate", "Win rate"),
    ("total_pnl_usd", "Net profit or loss (USD)"),
    ("n_trades", "Trades"),
    ("total_trading_costs_usd", "Trading costs (USD)"),
)
_Fields = tuple[tuple[str, str], ...]


@dataclasses.dataclass(frozen=True, slots=True)
class Section:
    """A report table shared between the two output formats.

    Attributes:
        title: Heading used above the table.
        source: File and optional nested field supplying the data.
        headers: Column headings.
        rows: Text cells or an empty tuple for an unfilled section.
    """

    title: str
    source: str
    headers: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]


def _fields(
    title: str, source: str, record: _records.Record, fields: _Fields
) -> Section:
    rows = ()
    # Keep empty cells in partial records so readers can distinguish a
    # missing measurement from a recorded zero.
    if any(key in record for key, _ in fields):
        rows = tuple(
            (label, _records.cell(record, key)) for key, label in fields
        )
    if not any(value for _, value in rows):
        rows = ()
    return Section(title, source, ("Field", "Value"), rows)


def _grid(title: str, path: str, values: object, fields: _Fields) -> Section:
    if values is None:
        values = []
    if not isinstance(values, list):
        raise ValueError(f"Expected an array for {path}")
    rows = []
    for item in values:
        record = _records.as_record(item, path)
        cells = tuple(_records.cell(record, key) for key, _ in fields)
        if any(cells):
            rows.append(cells)
    headers = tuple(label for _, label in fields)
    return Section(title, f"{_WALK_FORWARD} / {path}", headers, tuple(rows))


def _steps(manifest: _records.Record) -> Section:
    rows = []
    for name, value in _records.child(manifest, "steps").items():
        step = _records.as_record(value, "steps")
        status = _records.cell(step, "status")
        detail = _records.cell(step, "detail")
        if status == "caught":
            status = f"Caught: {detail}" if detail else "Caught"
            detail = ""
        rows.append((name, status, detail))
    headers = ("Check", "Status", "Evidence")
    if not any(detail for _, _, detail in rows):
        headers = headers[:2]
    return Section(
        "Validation checks",
        f"{_MANIFEST} / steps",
        headers,
        tuple(row[: len(headers)] for row in rows),
    )


def _description(manifest: _records.Record) -> Section:
    return _fields(
        "Purpose and development",
        _MANIFEST,
        manifest,
        (
            ("run_id", "Run identifier"),
            ("model", "Model"),
            ("version", "Version"),
            ("intended_use", "Intended use"),
            ("methodology", "Methodology"),
            ("assumptions", "Assumptions"),
            ("data_source", "Data source"),
            ("training_period", "Training period"),
            ("validation_period", "Validation period"),
            ("limitations", "Limitations"),
        ),
    )


def _governance(manifest: _records.Record) -> Section:
    return _fields(
        "Review and ongoing monitoring",
        _MANIFEST,
        manifest,
        (
            ("overall_ok", "Run checks passed"),
            ("reviewer", "Independent reviewer"),
            ("review_date", "Review date"),
            ("decision", "Review decision"),
            ("monitoring", "Monitoring plan"),
            ("remediation", "Remediation"),
        ),
    )


def _validation(report: _records.Record) -> Section:
    record = _records.child(report, "validation")
    scores = (
        ("dsr", "Deflated Sharpe ratio"),
        ("dsr_threshold", "Deflated Sharpe threshold"),
        ("passes_dsr", "Deflated Sharpe check passed"),
        ("pbo", "Probability of backtest overfitting"),
        ("pbo_threshold", "Overfitting threshold"),
        ("passes_pbo", "Overfitting check passed"),
        ("passes", "Combined check passed"),
    )
    counts = (
        ("n_trials", "Registered trials"),
        ("cumulative_trials_consumed", "Cumulative trials"),
        ("n_feature_variants_raw", "Raw feature count"),
        ("n_feature_variants_honest", "Features used for trial count"),
        ("n_scored_folds", "Scored folds"),
        ("selection_eligible", "Eligible for selection"),
        ("selection_reason", "Reason"),
    )
    # Keep thresholds and verdicts together when a score was requested.
    fields = scores if any(key in record for key, _ in scores) else ()
    fields += tuple(pair for pair in counts if pair[0] in record)
    return _fields(
        "Selection and overfitting checks",
        f"{_WALK_FORWARD} / validation",
        record,
        fields,
    )


def _walk_forward(report: _records.Record) -> list[Section]:
    calibration = _records.child(report, "walkforward_calibration_report")
    sections = [
        _fields(
            "Out-of-sample diagnostics",
            _WALK_FORWARD,
            report,
            (
                ("oos_brier_aggregated", "Brier score"),
                ("oos_hit_rate_aggregated", "Hit rate"),
                ("oos_base_rate_aggregated", "Base rate"),
            ),
        ),
        _fields(
            "Fold calibration",
            f"{_WALK_FORWARD} / walkforward_calibration_report",
            calibration,
            (("n_folds", "Folds"), ("meets_done", "Completion check passed")),
        ),
        _validation(report),
        _fields(
            "Net portfolio simulation",
            f"{_WALK_FORWARD} / portfolio_simulation",
            _records.child(report, "portfolio_simulation"),
            _NET_FIELDS,
        ),
    ]
    if "folds" in calibration:
        sections.insert(
            2,
            _grid(
                "Calibration by fold",
                "walkforward_calibration_report.folds",
                calibration["folds"],
                (
                    ("fold", "Fold"),
                    ("n_test", "Test rows"),
                    ("mean_probability", "Mean probability"),
                    ("event_rate", "Event rate"),
                    ("brier", "Brier score"),
                ),
            ),
        )
    return sections


def _stress(report: _records.Record) -> list[Section]:
    sections = []
    if "cost_stress_grid" in report:
        grid = _records.child(report, "cost_stress_grid")
        sections.append(
            _grid(
                "Cost sensitivity",
                "cost_stress_grid.rows",
                grid.get("rows"),
                (("multiplier", "Cost multiplier"),) + _NET_FIELDS,
            )
        )
    portfolio = _records.child(report, "portfolio_simulation")
    slices = _records.child(portfolio, "sliced_tearsheet")
    for axis, label in (
        ("per_year", "year"),
        ("per_regime", "regime"),
        ("per_vol_tercile", "volatility tercile"),
    ):
        if axis in slices:
            sections.append(_performance_slice(slices, axis, label))
    return sections


def _performance_slice(
    slices: _records.Record, axis: str, label: str
) -> Section:
    return _grid(
        f"Portfolio by {label}",
        f"portfolio_simulation.sliced_tearsheet.{axis}",
        slices[axis],
        (
            ("slice_key", "Group"),
            ("n_trades", "Trades"),
            ("net_pnl_usd", "Net profit or loss (USD)"),
            ("hit_rate", "Hit rate"),
            ("max_drawdown_pct", "Maximum drawdown (%)"),
        ),
    )


def _factor_alpha(report: _records.Record) -> list[Section]:
    section = _records.child(report, "factor_alpha_report")
    fields = (
        ("status", "Status"),
        ("panel_basis", "Panel basis"),
        ("n_obs", "Aligned observations"),
    )
    tables = []
    if section.get("status") == "ok":
        fields += (
            ("alpha_annualized", "Annualized alpha"),
            ("alpha_t_stat_hac", "Alpha t-statistic (HAC)"),
            ("r2", "R squared"),
        )
        tables.append(
            _grid(
                "Factor loadings",
                "factor_alpha_report.loadings",
                section.get("loadings"),
                (
                    ("factor", "Factor"),
                    ("beta", "Beta"),
                    ("t_stat", "t-statistic"),
                ),
            )
        )
    source = f"{_WALK_FORWARD} / factor_alpha_report"
    return [_fields("Factor regression", source, section, fields), *tables]


def _bootstrap(report: _records.Record) -> list[Section]:
    section = _records.child(report, "equity_curve_bootstrap")
    source = f"{_WALK_FORWARD} / equity_curve_bootstrap"
    fields = (("status", "Status"), ("n_obs", "Observations"))
    tables = []
    if section.get("status") == "ok":
        fields += (
            ("block_length", "Block length"),
            ("p_losing_year", "Probability of a losing year"),
            ("losing_year_basis", "Losing year basis"),
        )
        tables.append(
            _fields(
                "Drawdown quantiles (%)",
                f"{source}.drawdown_pct_quantiles",
                _records.child(section, "drawdown_pct_quantiles"),
                (("p05", "p05"), ("p50", "p50"), ("p95", "p95")),
            )
        )
        tables.append(
            _fields(
                "Time under water (days)",
                f"{source}.time_under_water_days_quantiles",
                _records.child(section, "time_under_water_days_quantiles"),
                (("p95", "p95"),),
            )
        )
    return [_fields("Equity curve bootstrap", source, section, fields), *tables]


def _capacity(report: _records.Record) -> list[Section]:
    section = _records.child(report, "capacity_note")
    fields = (("status", "Status"),)
    tables = []
    if section.get("status") == "ok":
        fields += (
            ("book_capacity_advisory_usd", "Estimated capacity (USD)"),
            ("n_symbols", "Symbols"),
        )
        tables.append(
            _grid(
                "Capacity constraints",
                "capacity_note.top_bindings",
                section.get("top_bindings"),
                (("symbol", "Symbol"), ("binding_usd", "Constraint (USD)")),
            )
        )
    source = f"{_WALK_FORWARD} / capacity_note"
    return [_fields("Capacity estimate", source, section, fields), *tables]


def _analytics(report: _records.Record) -> list[Section]:
    sections = []
    if "factor_alpha_report" in report:
        sections.extend(_factor_alpha(report))
    if "equity_curve_bootstrap" in report:
        sections.extend(_bootstrap(report))
    if "capacity_note" in report:
        sections.extend(_capacity(report))
    return sections


def _lockbox(run: _records.Run) -> list[Section]:
    window = _fields(
        "Reserved window",
        f"{_MANIFEST} / lockbox",
        _records.child(run.manifest, "lockbox"),
        (
            ("applied", "Reservation applied"),
            ("research_end", "Research end"),
            ("data_end", "Data end"),
            ("look_count", "Recorded looks"),
        ),
    )
    if run.lockbox is None:
        if window.rows:
            rows = window.rows + (("Reserved window outcomes", "Withheld"),)
            window = dataclasses.replace(window, rows=rows)
        return [window]
    return [
        window,
        _fields(
            "Reserved window outcomes",
            "lockbox_report.json / portfolio_simulation",
            _records.child(run.lockbox, "portfolio_simulation"),
            (
                ("total_pnl_usd", "Net profit or loss (USD)"),
                ("sharpe_ratio_annualized", "Annualized Sharpe ratio"),
            ),
        ),
    ]


def assemble(run: _records.Run) -> tuple[Section, ...]:
    """Select the model description, validation evidence and review records.

    Args:
        run: Parsed run records.

    Returns:
        Ordered sections for both rendering formats.

    Raises:
        ValueError: An input field has the wrong shape.
    """
    return (
        _description(run.manifest),
        _steps(run.manifest),
        *_walk_forward(run.walk_forward),
        *_stress(run.walk_forward),
        *_analytics(run.walk_forward),
        *_lockbox(run),
        _governance(run.manifest),
    )
