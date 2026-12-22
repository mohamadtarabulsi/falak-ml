# SPDX-License-Identifier: SUL-1.0
"""Standalone HTML for panel forecasts, with no scripts or network requests."""

import html
import itertools

import pandas as pd

from falak_ml.forecast.runner import Run

_SERIES = 20
_HISTORY = 56
_HORIZON = 56
_STYLE = """
*{box-sizing:border-box}
body{background:#f3f6f8;color:#192f43;margin:0;font:15px/1.5 system-ui,
sans-serif;font-variant-numeric:tabular-nums;overflow-wrap:anywhere}
main{max-width:1120px;margin:auto;padding:32px 3vw}
header{border-top:4px solid #08776e;display:flex;justify-content:space-between;
align-items:center;padding-top:16px;gap:12px;flex-wrap:wrap}
header b{letter-spacing:.13em;text-transform:uppercase;color:#08776e}
h1,h2{letter-spacing:-.035em;margin:6px 0;line-height:1.2}
h1{font-size:clamp(28px,4vw,38px)}
p,dt,header span,th{font-size:14px;color:#50657a}
p{margin:8px 0}
section{background:white;margin:20px 0;padding:clamp(14px,3vw,28px);
border:1px solid #dce4e9;border-radius:16px;box-shadow:0 4px 12px #102e4205}
.tabs{display:flex;flex-wrap:wrap;gap:8px}
input{width:1px;height:1px;position:absolute;clip-path:inset(50%)}
label{border:1px solid #c8d5df;padding:5px 18px;border-radius:24px;
cursor:pointer;font-weight:600;max-width:100%}
input:checked+label{background:#173952;color:white;border-color:#173952}
input:focus-visible+label{outline:3px solid #e9964d;outline-offset:2px}
article{display:none;order:1;flex-basis:100%;min-width:0}
input:checked+label+article{display:block}
dl{background:#f4f8fa;border-radius:10px;display:grid;
grid-template-columns:repeat(4,1fr);padding:16px;gap:14px}
dd{font-weight:650;font-size:19px;letter-spacing:-.02em;margin:0}
@media(max-width:720px){dl{grid-template-columns:repeat(2,1fr)}}
.legend{display:flex;gap:20px;flex-wrap:wrap;font-weight:600;font-size:13px}
.legend span:before{content:"";display:inline-block;margin-right:6px;
width:18px;height:4px;background:currentColor;vertical-align:middle}
.legend span:first-child{color:#08776e}
.legend span:nth-child(2){color:#b34a13}
.legend span.band:before{height:12px;background:#ffdabf}
.scroll{overflow-x:auto}
svg{display:block;width:100%;font-size:14px;fill:#50657a}
polyline{fill:none;stroke-width:3;stroke-linecap:round;stroke-linejoin:round}
summary{cursor:pointer;color:#08776e;font-weight:600;padding-top:14px}
table{border-collapse:collapse;text-align:right;width:100%;font-size:14px;
margin:12px 0}
th,td{padding:10px;border-bottom:1px solid #e2e9ef;white-space:nowrap}
th{background:#f4f8fa;font-weight:600}
th:first-child,td:first-child{text-align:left}
tbody tr:hover{background:#f1f9f8}
dt span{display:inline-block}
@media(max-width:720px){
svg{width:90%;margin-left:auto;font-size:30px;overflow:visible}
svg polyline{stroke-width:5}
svg circle{r:5}
.legend{column-gap:10px;row-gap:4px;margin-bottom:10px}
dt span{display:block}
dd{font-size:17px}
}
"""


def _date(stamp: pd.Timestamp) -> str:
    return html.escape(str(stamp).removesuffix(" 00:00:00"))


def _number(value: float) -> str:
    if pd.isna(value):
        return "—"
    if abs(value) >= 1e6 or 0 < abs(value) < 0.01:
        return f"{value:.4g}"
    return f"{value:,.2f}"


def _percent(value: float) -> str:
    return "—" if pd.isna(value) else f"{value:.1%}"


def _table(headings: tuple[str, ...], rows: list[tuple[str, ...]]) -> str:
    """Renders already escaped table cells."""
    header = "".join(f"<th>{name}</th>" for name in headings)
    body = "".join(
        "<tr><td>" + "</td><td>".join(row) + "</td></tr>" for row in rows
    )
    return (
        f'<div class="scroll"><table><thead><tr>{header}</tr></thead>'
        f"<tbody>{body}</tbody></table></div>"
    )


def _leaderboard(board: pd.DataFrame) -> str:
    headings = (
        "Model",
        "Rows",
        "MAE",
        "RMSE",
        "Bias",
        "WAPE",
        "Intervals",
        "Coverage",
    )
    if "smape" in board:
        headings += ("sMAPE (%)",)
    if "score" in board:
        headings += ("Balanced score / 100",)
    if "direction_penalty" in board:
        headings += ("Combined loss",)
    direction = {"n_misses", "miss_rate", "direction_accuracy"}.issubset(board)
    note = ""
    if direction:
        headings += ("Misses", "Miss rate", "Direction accuracy")
        note = (
            "<p>Compare the forecast and actual with the last value "
            "available when the forecast was made. A miss means their "
            "directions (up, down or flat) differ. Direction accuracy "
            "is the share that match.</p>"
        )
    rows = []
    for row in board.itertuples():
        cells = (
            html.escape(row.model),
            f"{row.n:,}",
            _number(row.mae),
            _number(row.rmse),
            _number(row.bias),
            _percent(row.wape),
            f"{row.n_intervals:,}",
            _percent(row.coverage),
        )
        if "smape" in board:
            cells += (_number(row.smape),)
        if "score" in board:
            cells += (_number(row.score),)
        if "direction_penalty" in board:
            cells += (_number(row.loss),)
        if direction:
            cells += (
                f"{row.n_misses:,}",
                _percent(row.miss_rate),
                _percent(row.direction_accuracy),
            )
        rows.append(cells)
    return _table(headings, rows) + note


def _chart(past: pd.DataFrame, future: pd.DataFrame) -> str:
    """Draws elapsed time and splits the band at each unavailable interval."""
    actual = list(past.itertuples())
    upcoming = list(future.itertuples())
    first, last = actual[0].ds, upcoming[-1].ds
    values = [row.actual for row in actual] + [
        row.prediction for row in upcoming
    ]
    for row in upcoming:
        if pd.notna(row.lower):
            values.extend([row.lower, row.upper])
    scale = max(map(abs, values)) or 1
    low, high = min(values) / scale, max(values) / scale

    def x(stamp):
        return 94 + 838 * (stamp.value - first.value) / (
            last.value - first.value
        )

    def y(value):
        if high == low:
            return 132
        return 236 - 208 * (value / scale - low) / (high - low)

    def point(stamp, value):
        return f"{x(stamp):.2f},{y(value):.2f}"

    divide = (x(actual[-1].ds) + x(upcoming[0].ds)) / 2
    pieces = [
        '<div class="scroll"><svg viewBox="0 0 960 282" role="img" '
        'aria-label="Actuals followed by forecasts in target units">',
        f'<rect x="{divide}" y="12" width="{950-divide}" height="238" '
        'fill="#fff8f2"/>',
        f'<path d="M{divide} 12v238" stroke="#b34a13" stroke-dasharray="4 4"/>',
        f'<text x="94" y="272">{_date(first)}</text>',
        f'<text x="932" y="272" text-anchor="end">{_date(last)}</text>',
    ]
    for index in (range(5) if high != low else [2]):
        value = (low * (4 - index) + high * index) / 4 * scale
        height = 236 - index * 52
        pieces.append(
            f'<path d="M94 {height}h838" stroke="#dce4ea"/>'
            f'<text x="84" y="{height+5}" text-anchor="end">'
            f"{_number(value)}</text>"
        )

    for bounded, group in itertools.groupby(
        upcoming, key=lambda item: pd.notna(item.lower)
    ):
        if not bounded:
            continue
        span = list(group)
        edge = [point(row.ds, row.upper) for row in span]
        edge.extend(point(row.ds, row.lower) for row in reversed(span))
        pieces.append(
            f'<polygon points="{" ".join(edge)}" fill="#ffdabf" '
            f'stroke="#ffdabf" stroke-width="{6 if len(span)==1 else 1}"/>'
        )

    history = [point(row.ds, row.actual) for row in actual]
    predictions = [history[-1]] + [
        point(row.ds, row.prediction) for row in upcoming
    ]
    pieces.extend(
        [
            f'<polyline points="{" ".join(history)}" stroke="#08776e"/>',
            f'<polyline points="{" ".join(predictions)}" stroke="#b34a13"/>',
        ]
    )
    for rows, name, color in (
        (actual, "actual", "#08776e"),
        (upcoming, "prediction", "#b34a13"),
    ):
        for row in rows:
            value = getattr(row, name)
            pieces.append(
                f'<circle cx="{x(row.ds)}" cy="{y(value)}" r="3.5" '
                f'fill="{color}"><title>{_date(row.ds)} · {_number(value)}'
                "</title></circle>"
            )
    return "".join(pieces) + "</svg></div>"


def _move(value: float, reference: float) -> str:
    if value == reference:
        return "Flat"
    return "Up" if value > reference else "Down"


def _panel(past: pd.DataFrame, future: pd.DataFrame, *, direction: bool) -> str:
    headings = ("Date", "Forecast", "Lower", "Upper", "Model")
    if direction:
        headings += ("Direction", "Reference")
    rows = []
    for row in future.itertuples():
        cells = (
            _date(row.ds),
            _number(row.prediction),
            _number(row.lower),
            _number(row.upper),
            html.escape(getattr(row, "selected_model", row.model)),
        )
        if direction:
            cells += (
                _move(row.prediction, row.reference),
                _number(row.reference),
            )
        rows.append(cells)
    latest = past.iloc[-1]
    date, prediction, lower, upper, model = rows[0][:5]
    if direction:
        prediction += f" · {rows[0][5]}"
    bounds = f"{lower} to {upper}" if lower != "—" else "—"
    band = ""
    if future["lower"].notna().any():
        band = '<span class="band">Prediction interval</span>'
    return f"""
<article>
<dl>
<div><dt>Actual · <span>{_date(latest.ds)}</span></dt>
<dd>{_number(latest.actual)}</dd></div>
<div><dt>Forecast · <span>{date}</span></dt>
<dd>{prediction}</dd></div>
<div><dt>Next interval</dt><dd>{bounds}</dd></div>
<div><dt>Next model</dt><dd>{model}</dd></div>
</dl>
<div class="legend"><span>Actual</span><span>Forecast</span>{band}</div>
{_chart(past, future)}
<details><summary>Forecast values by date</summary>
{_table(headings, rows)}
</details>
</article>"""


def report(result: Run) -> str:
    """Builds a self-contained HTML report of a completed forecast run.

    Args:
        result: Output of forecast.run. The chart uses auto when enabled,
            otherwise the model ranked first on the leaderboard.

    Returns:
        HTML to save with UTF-8 encoding. Includes the full leaderboard and
        up to 20 series with their last 56 distinct backtest dates and first
        56 future dates. No scripts or external files are needed.
    """
    board = result.leaderboard
    direction = "miss_rate" in board
    metric = "sMAPE" if "smape" in board else "MAE"
    ranking = (
        "symmetric mean absolute percentage error (sMAPE)"
        if "smape" in board
        else "mean absolute error (MAE)"
    )
    if "score" in board:
        metric = "balanced loss"
        ranking = (
            "balanced loss across value, direction, bias, large errors "
            "and lead consistency"
        )
    elif "direction_penalty" in board:
        penalty = float(board["direction_penalty"].iat[0])
        ranking = f"{ranking} plus {penalty:g} times the miss rate"
        metric = "combined loss"
    elif "miss_rate" in board:
        metric = "miss rate"
        ranking = f"miss rate, then {ranking}"
    model = result.leaderboard.iloc[0]["model"]
    if result.future["model"].eq("auto").any():
        model = "auto"
        note = (
            "Auto selects a model for each series and forecast lead using "
            "only errors available before the forecast origin."
        )
    else:
        note = (
            f"Showing {html.escape(model)}, the model with the lowest "
            f"backtest {metric} across all series."
        )
    future = result.future[result.future["model"] == model]
    if "lower" not in future:
        future = future.assign(lower=float("nan"), upper=float("nan"))
    periods = future["ds"].nunique()
    origins = result.backtest["origin"].nunique()
    series = future["unique_id"].unique()
    visible = series[:_SERIES]
    future = future[future["unique_id"].isin(visible)]
    past = result.backtest
    past = past[past["unique_id"].isin(visible) & (past["model"] == model)]
    past = past.drop_duplicates(["unique_id", "ds"]).sort_values("ds")
    tabs = []
    for index, key in enumerate(visible):
        history = past[past["unique_id"] == key].tail(_HISTORY)
        live = future[future["unique_id"] == key].sort_values("ds")
        checked = " checked" if index == 0 else ""
        tabs.append(
            f'<input name="series" type="radio" id="s{index}"{checked}>'
            f'<label for="s{index}">{html.escape(str(key))}</label>'
            + _panel(history, live.head(_HORIZON), direction=direction)
        )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Forecast report · Falak ML</title><style>{_STYLE}</style>
</head><body><main>
<header><b>Falak ML</b>
<span>{len(series):,} series ·
{periods:,} forecast period{"s" if periods != 1 else ""}
· {origins:,} backtest origin{"s" if origins != 1 else ""}</span></header>
<h1>Forecast report</h1>
<p>{note}</p>
<section>
<div class="tabs">{"".join(tabs)}</div>
<p>Showing {len(visible)} of {len(series):,} series, up to {_HISTORY} recent
backtest dates and up to {_HORIZON} forecast periods. Values use the
target’s units. A dash means the value is unavailable.</p>
</section>
<section>
<h2>Backtest leaderboard</h2>
<p>All series and forecast origins, ranked by {ranking}.</p>
{_leaderboard(result.leaderboard)}
<p>MAE and root mean squared error (RMSE) use target units. Lower is better.
Positive bias means the model overpredicted on average.</p>
<p>WAPE divides total absolute error by total absolute actuals and is
undefined when all actuals are zero. Coverage is the share of reported
intervals containing the actual. Early forecasts may lack calibration data.</p>
</section>
</main></body></html>"""
