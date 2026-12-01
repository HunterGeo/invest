"""Backtest reporting: a plain-text summary table and a self-contained HTML report.

The HTML report has no external assets: charts are inline SVG rendered here, styling is
an inline ``<style>`` block (light + dark themes) and a few lines of inline JS add hover
crosshairs/tooltips. Everything stays readable with JS disabled (tables carry the numbers).
"""

from __future__ import annotations

import html
import json
import math
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from coinbot.backtest.metrics import drawdown_series, monthly_returns, period_closes

# ----------------------------------------------------------------------------- formatting
def _pct(x: float, nd: int = 1) -> str:
    return "-" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x * 100:.{nd}f}%"


def _num(x: float, nd: int = 2) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "-"
    if isinstance(x, float) and math.isinf(x):
        return "inf"
    return f"{x:.{nd}f}"


def _int(x: float) -> str:
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{int(round(x)):,}"


def _jpy(x: float) -> str:
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:,.0f}"


def _rows(result) -> list[dict[str, Any]]:
    """Summary rows: portfolio, styles, sleeves, benchmarks."""
    rows: list[dict[str, Any]] = [
        {"name": "Portfolio", "kind": "total", "m": result.metrics, "equity": result.equity}
    ]
    for style, m in result.style_metrics.items():
        rows.append({"name": f"Style: {style}", "kind": "style", "m": m, "equity": result.equity_by_style.get(style)})
    for sid, sr in result.sleeves.items():
        rows.append(
            {
                "name": sid,
                "kind": f"{sr.style.value} {sr.timeframe} {sr.strategy_name}",
                "m": sr.metrics,
                "equity": sr.equity,
            }
        )
    for sym, m in result.benchmark_metrics.items():
        rows.append({"name": f"B&H {sym}", "kind": "benchmark", "m": m, "equity": result.benchmarks.get(sym)})
    return rows


# ----------------------------------------------------------------------------- text table
def summary_table(result) -> str:
    """Plain-text table: portfolio, each style, each sleeve and buy & hold benchmarks."""
    head = ["", "detail", "CAGR", "MaxDD", "Sharpe", "Calmar", "Trades", "Win%", "Fees JPY", "Final JPY"]
    lines = []
    for r in _rows(result):
        m = r["m"]
        is_bh = r["kind"] == "benchmark"
        lines.append(
            [
                r["name"],
                "" if r["kind"] in ("total", "style", "benchmark") else r["kind"],
                _pct(m.get("cagr")),
                _pct(m.get("max_drawdown")),
                _num(m.get("sharpe")),
                _num(m.get("calmar")),
                "-" if is_bh else _int(m.get("num_round_trips")),
                "-" if is_bh else _pct(m.get("win_rate"), 0),
                "-" if is_bh else _jpy(m.get("fees_paid")),
                _jpy(m.get("final_equity")),
            ]
        )
    widths = [max(len(str(x)) for x in col) for col in zip(head, *lines)]
    def fmt(row: Sequence[str]) -> str:
        cells = [str(row[0]).ljust(widths[0]), str(row[1]).ljust(widths[1])]
        cells += [str(c).rjust(w) for c, w in zip(row[2:], widths[2:])]
        return "  ".join(cells).rstrip()
    sep = "-" * len(fmt(head))
    out = []
    if result.start is not None:
        out.append(
            f"Backtest {result.start:%Y-%m-%d %H:%M} -> {result.end:%Y-%m-%d %H:%M} UTC, "
            f"capital {result.capital:,.0f} JPY, risk events: {len(result.events)}"
        )
    out += [fmt(head), sep]
    n_top = 1 + len(result.style_metrics)
    n_sleeves = len(result.sleeves)
    for i, row in enumerate(lines):
        if i in (n_top, n_top + n_sleeves) and i < len(lines):
            out.append(sep)
        out.append(fmt(row))
    return "\n".join(out)


# ----------------------------------------------------------------------------- svg helpers
_SERIES_VARS = ["--s1", "--s2", "--s3", "--s4", "--s5", "--s6"]


def _chart_points(s: pd.Series, max_points: int = 2500) -> pd.Series:
    s = pd.Series(s, dtype=float).dropna()
    if len(s) <= max_points:
        return s
    d = period_closes(s, "1D")
    d.index = d.index + pd.Timedelta(days=1)  # bucket label -> mark time (midnight after the day)
    if len(d) > max_points:
        d = period_closes(s, "W")
    return d


def _nice_step(span: float, n: int) -> float:
    raw = span / max(1, n)
    mag = 10 ** math.floor(math.log10(raw)) if raw > 0 else 1.0
    for m in (1, 2, 2.5, 5, 10):
        if span / (m * mag) <= n:
            return m * mag
    return 10 * mag


def _lin_ticks(lo: float, hi: float, n: int = 5) -> list[float]:
    if not (hi > lo):
        lo, hi = lo - 1, hi + 1
    step = _nice_step(hi - lo, n)
    start = math.ceil(lo / step - 1e-9) * step
    out = []
    v = start
    while v <= hi + step * 1e-9:
        out.append(round(v, 10))
        v += step
    return out


def _log_ticks(lo: float, hi: float) -> list[float]:
    lo, hi = max(lo, 1e-12), max(hi, 1e-12)
    for mults in ((1, 2, 5), (1,)):
        ticks = []
        for e in range(math.floor(math.log10(lo)) - 1, math.ceil(math.log10(hi)) + 1):
            for m in mults:
                v = m * 10.0**e
                if lo <= v <= hi:
                    ticks.append(v)
        if 2 <= len(ticks) <= 8:
            return ticks
    return [t for t in _lin_ticks(lo, hi, 4) if t > 0]


def _time_ticks(t0: pd.Timestamp, t1: pd.Timestamp) -> tuple[list[pd.Timestamp], str]:
    for freq, fmt in (("YS", "%Y"), ("QS", "%b %Y"), ("MS", "%b %Y"), ("W-MON", "%d %b"), ("D", "%d %b"), ("6h", "%d %H:%M"), ("h", "%H:%M")):
        ticks = list(pd.date_range(t0.ceil("D") if freq not in ("6h", "h") else t0.ceil("h"), t1, freq=freq))
        if 2 <= len(ticks) <= 10:
            return ticks, fmt
        if len(ticks) > 10 and freq == "YS":
            step = math.ceil(len(ticks) / 8)
            return ticks[::step], fmt
    return [t0, t1], "%Y-%m-%d"


def _fmt_tick(v: float, kind: str) -> str:
    if abs(v) < 1e-12:
        v = 0.0
    if kind == "pct":
        return f"{v * 100:.0f}%" if abs(v) >= 0.1 or v == 0 else f"{v * 100:.1f}%"
    if abs(v) >= 10_000:
        return f"{v / 1000:,.0f}K"
    if abs(v) >= 100 or v == int(v):
        return f"{v:,.0f}"
    return f"{v:.3g}"


def _line_chart(
    chart_id: str,
    series: list[tuple[str, str, pd.Series]],
    *,
    kind: str = "index",
    log: bool = False,
    width: int = 960,
    height: int = 300,
    area_first: bool = False,
    y_max: float | None = None,
) -> tuple[str, dict[str, Any]]:
    """Return (svg, hover-data). series: (name, css var, values)."""
    ml, mr, mt, mb = 60, 16, 12, 28
    pw, ph = width - ml - mr, height - mt - mb
    pts = [(name, var, _chart_points(s)) for name, var, s in series if s is not None and len(s.dropna())]
    if not pts:
        return f'<svg viewBox="0 0 {width} {height}" class="chart"></svg>', {}
    t_all = pd.DatetimeIndex(sorted(set().union(*[set(p.index) for _, _, p in pts])))
    t0, t1 = t_all[0], t_all[-1]
    span_ns = max(1, t1.value - t0.value)
    vals = np.concatenate([p.to_numpy() for _, _, p in pts])
    vals = vals[np.isfinite(vals)]
    lo, hi = float(vals.min()), float(vals.max())
    if y_max is not None:
        hi = max(hi, y_max)
    if log:
        lo = max(lo, 1e-9)
        ylo, yhi = math.log10(lo) - 0.02, math.log10(hi) + 0.02
        ticks = _log_ticks(lo, hi)
        fy = lambda v: mt + ph - (math.log10(max(v, 1e-12)) - ylo) / (yhi - ylo) * ph  # noqa: E731
    else:
        ticks = _lin_ticks(lo, hi, 5)
        ylo, yhi = min(lo, ticks[0]), max(hi, ticks[-1])
        if yhi - ylo <= 0:
            yhi = ylo + 1
        fy = lambda v: mt + ph - (v - ylo) / (yhi - ylo) * ph  # noqa: E731
    fx = lambda t: ml + (t.value - t0.value) / span_ns * pw  # noqa: E731

    parts = [
        f'<svg viewBox="0 0 {width} {height}" class="chart" role="img" '
        f'aria-label="{html.escape(", ".join(n for n, _, _ in pts))}" data-chart="{chart_id}">'
    ]
    # grid + y labels
    for tv in ticks:
        y = fy(tv)
        if y < mt - 0.5 or y > mt + ph + 0.5:
            continue
        parts.append(f'<line class="grid" x1="{ml}" x2="{ml + pw}" y1="{y:.1f}" y2="{y:.1f}"/>')
        parts.append(f'<text class="tick" x="{ml - 8}" y="{y + 4:.1f}" text-anchor="end">{_fmt_tick(tv, kind)}</text>')
    xt, xfmt = _time_ticks(t0, t1)
    for t in xt:
        x = fx(t)
        if ml - 1 <= x <= ml + pw + 1:
            parts.append(f'<line class="xtick" x1="{x:.1f}" x2="{x:.1f}" y1="{mt + ph}" y2="{mt + ph + 4}"/>')
            parts.append(f'<text class="tick" x="{x:.1f}" y="{mt + ph + 18}" text-anchor="middle">{t.strftime(xfmt)}</text>')
    parts.append(f'<line class="baseline" x1="{ml}" x2="{ml + pw}" y1="{mt + ph}" y2="{mt + ph}"/>')
    # series (draw first series last so it sits on top)
    for idx in reversed(range(len(pts))):
        name, var, p = pts[idx]
        xs = [fx(t) for t in p.index]
        ys = [fy(v) for v in p.to_numpy()]
        d = "M" + "L".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))
        if area_first and idx == 0:
            base_y = fy(0.0) if not log else mt + ph
            parts.append(
                f'<path class="area" d="{d}L{xs[-1]:.1f},{base_y:.1f}L{xs[0]:.1f},{base_y:.1f}Z" '
                f'style="fill:var({var})"/>'
            )
        parts.append(f'<path class="line" d="{d}" style="stroke:var({var})"/>')
    parts.append(f'<line class="xhair" x1="0" x2="0" y1="{mt}" y2="{mt + ph}" visibility="hidden"/>')
    parts.append("</svg>")

    # hover data on a common time grid (union index, forward filled)
    hover = {
        "t": [int(t.value // 1_000_000) for t in t_all],
        "x0": ml,
        "x1": ml + pw,
        "w": width,
        "kind": kind,
        "series": [
            {
                "name": name,
                "var": var,
                "v": [None if not math.isfinite(v) else round(float(v), 6) for v in p.reindex(t_all).ffill().to_numpy()],
            }
            for name, var, p in pts
        ],
    }
    return "".join(parts), hover


def _sparkline(s: pd.Series | None, width: int = 120, height: int = 28) -> str:
    if s is None or len(s.dropna()) < 2:
        return ""
    p = _chart_points(s, 300)
    if len(p) > 300:
        p = p.iloc[:: math.ceil(len(p) / 300)]
    v = p.to_numpy(dtype=float)
    lo, hi = float(np.nanmin(v)), float(np.nanmax(v))
    if hi - lo <= 0:
        hi = lo + 1
    n = len(v)
    pts = "L".join(
        f"{2 + i / (n - 1) * (width - 4):.1f},{2 + (1 - (x - lo) / (hi - lo)) * (height - 4):.1f}" for i, x in enumerate(v)
    )
    up = v[-1] >= v[0]
    return (
        f'<svg class="spark" viewBox="0 0 {width} {height}" width="{width}" height="{height}" aria-hidden="true">'
        f'<path d="M{pts}" style="stroke:var({"--s1" if up else "--neg"})"/></svg>'
    )


def _legend(items: list[tuple[str, str]]) -> str:
    return '<div class="legend">' + "".join(
        f'<span class="key"><span class="swatch" style="background:var({var})"></span>{html.escape(name)}</span>'
        for name, var in items
    ) + "</div>"


# ----------------------------------------------------------------------------- html report
_CSS = """
:root{color-scheme:light;--page:#f9f9f7;--surface:#fcfcfb;--ink:#0b0b0b;--ink2:#52514e;--muted:#898781;
--grid:#e1e0d9;--axis:#c3c2b7;--ring:rgba(11,11,11,.10);--s1:#2a78d6;--s2:#eb6834;--s3:#1baf7a;--s4:#898781;
--neg:#e34948;--pos:#2a78d6;--mid:#f0efec;--good:#006300;--bad:#d03b3b}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){color-scheme:dark;--page:#0d0d0d;--surface:#1a1a19;
--ink:#f0efec;--ink2:#c3c2b7;--muted:#898781;--grid:#2c2c2a;--axis:#383835;--ring:rgba(255,255,255,.10);--s1:#3987e5;
--s2:#d95926;--s3:#199e70;--s4:#898781;--neg:#e66767;--pos:#3987e5;--mid:#383835;--good:#0ca30c;--bad:#e66767}}
:root[data-theme="dark"]{color-scheme:dark;--page:#0d0d0d;--surface:#1a1a19;--ink:#f0efec;--ink2:#c3c2b7;--muted:#898781;
--grid:#2c2c2a;--axis:#383835;--ring:rgba(255,255,255,.10);--s1:#3987e5;--s2:#d95926;--s3:#199e70;--s4:#898781;
--neg:#e66767;--pos:#3987e5;--mid:#383835;--good:#0ca30c;--bad:#e66767}
*{box-sizing:border-box}
body{margin:0;background:var(--page);color:var(--ink);font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1080px;margin:0 auto;padding:24px 16px 48px}
h1{font-size:22px;margin:0 0 4px}h2{font-size:16px;margin:0 0 12px}
.sub{color:var(--ink2);margin:0 0 20px}
.card{background:var(--surface);border:1px solid var(--ring);border-radius:10px;padding:16px;margin:0 0 16px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin:0 0 16px}
.tile{background:var(--surface);border:1px solid var(--ring);border-radius:10px;padding:12px 14px}
.tile .label{color:var(--ink2);font-size:12px}.tile .value{font-size:22px;font-weight:600;margin-top:2px}
.tile .delta{font-size:12px;color:var(--muted)}
.chart-wrap{position:relative;overflow-x:auto}
svg.chart{display:block;width:100%;min-width:640px;height:auto}
svg.chart text{font-size:11px;fill:var(--muted);font-variant-numeric:tabular-nums}
svg.chart .grid{stroke:var(--grid);stroke-width:1}
svg.chart .baseline,svg.chart .xtick{stroke:var(--axis);stroke-width:1}
svg.chart .line{fill:none;stroke-width:2;stroke-linejoin:round;stroke-linecap:round}
svg.chart .area{opacity:.10;stroke:none}
svg.chart .xhair{stroke:var(--muted);stroke-width:1}
.legend{display:flex;flex-wrap:wrap;gap:14px;margin:0 0 8px;color:var(--ink2);font-size:12px}
.key{display:inline-flex;align-items:center;gap:6px}.swatch{width:14px;height:2px;border-radius:1px;display:inline-block}
.head{display:flex;justify-content:space-between;align-items:baseline;gap:12px;flex-wrap:wrap}
.toggle{display:inline-flex;border:1px solid var(--ring);border-radius:8px;overflow:hidden;font-size:12px}
.toggle label{padding:4px 10px;cursor:pointer;color:var(--ink2)}
input.scale{position:absolute;opacity:0;pointer-events:none;width:0;height:0}
#scale-lin:checked~.head label[for=scale-lin],#scale-log:checked~.head label[for=scale-log]{background:var(--mid);color:var(--ink);font-weight:600}
#scale-lin:checked~.chart-wrap .v-log,#scale-log:checked~.chart-wrap .v-lin{display:none}
.tip{position:absolute;pointer-events:none;background:var(--surface);border:1px solid var(--ring);border-radius:8px;
padding:8px 10px;font-size:12px;box-shadow:0 4px 14px rgba(0,0,0,.12);min-width:150px;display:none;z-index:2}
.tip .when{color:var(--muted);margin-bottom:4px}.tip .row{display:flex;align-items:center;gap:8px;justify-content:space-between}
.tip .row b{font-variant-numeric:tabular-nums}.tip .nm{display:inline-flex;align-items:center;gap:6px;color:var(--ink2)}
.tbl-wrap{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{padding:6px 8px;text-align:right;white-space:nowrap;border-bottom:1px solid var(--grid)}
th{color:var(--ink2);font-weight:600;font-size:12px}
td.l,th.l{text-align:left}td.k{color:var(--muted);font-size:12px;text-align:left}
tr.sep td{border-top:1px solid var(--axis)}
svg.spark path{fill:none;stroke-width:1.5}
table.heat td{text-align:center;min-width:52px;border:2px solid var(--surface);border-radius:4px}
table.heat td.strong{color:#fff}table.heat td.na{color:var(--muted)}
ul.events{margin:0;padding-left:18px}ul.events li{margin:2px 0}
.muted{color:var(--muted)}pre{white-space:pre;overflow-x:auto;font-size:12px;margin:0}
details summary{cursor:pointer;color:var(--ink2)}
"""

_JS = """
(function(){
function fmt(v,kind){if(v===null||v===undefined)return'-';
 if(kind==='pct')return(v*100).toFixed(1)+'%';
 if(kind==='index')return v.toFixed(1)+'  ('+(v>=100?'+':'')+(v-100).toFixed(1)+'%)';
 return v.toLocaleString(undefined,{maximumFractionDigits:0});}
function bs(a,x){var lo=0,hi=a.length-1;while(hi-lo>1){var m=(lo+hi)>>1;if(a[m]<=x)lo=m;else hi=m;}
 return (x-a[lo]<a[hi]-x)?lo:hi;}
document.querySelectorAll('.chart-wrap[data-hover]').forEach(function(wrap){
 var d=JSON.parse(document.getElementById(wrap.getAttribute('data-hover')).textContent);
 if(!d.t||!d.t.length)return;
 var tip=document.createElement('div');tip.className='tip';wrap.appendChild(tip);
 var t0=d.t[0],t1=d.t[d.t.length-1];
 function show(ev){
  var svg=null;wrap.querySelectorAll('svg.chart').forEach(function(s){if(s.getBoundingClientRect().width>0)svg=s;});
  if(!svg)return;var r=svg.getBoundingClientRect();
  var x=(ev.clientX-r.left)*d.w/r.width;if(x<d.x0||x>d.x1){hide();return;}
  var t=t0+(x-d.x0)/(d.x1-d.x0)*(t1-t0);var i=bs(d.t,t);
  var xi=d.x0+(d.t[i]-t0)/((t1-t0)||1)*(d.x1-d.x0);
  wrap.querySelectorAll('.xhair').forEach(function(l){l.setAttribute('x1',xi);l.setAttribute('x2',xi);l.setAttribute('visibility','visible');});
  tip.textContent='';var w=document.createElement('div');w.className='when';
  w.textContent=new Date(d.t[i]).toISOString().slice(0,16).replace('T',' ')+' UTC';tip.appendChild(w);
  d.series.forEach(function(s){var row=document.createElement('div');row.className='row';
   var nm=document.createElement('span');nm.className='nm';var k=document.createElement('span');k.className='swatch';
   k.style.background='var('+s.var+')';nm.appendChild(k);nm.appendChild(document.createTextNode(s.name));
   var b=document.createElement('b');b.textContent=fmt(s.v[i],d.kind);row.appendChild(nm);row.appendChild(b);tip.appendChild(row);});
  tip.style.display='block';var wr=wrap.getBoundingClientRect();
  var px=(xi/d.w)*r.width+(r.left-wr.left)+wrap.scrollLeft;var left=px+14;
  if(left+tip.offsetWidth>wrap.scrollLeft+wrap.clientWidth)left=px-14-tip.offsetWidth;
  tip.style.left=left+'px';tip.style.top='8px';}
 function hide(){tip.style.display='none';wrap.querySelectorAll('.xhair').forEach(function(l){l.setAttribute('visibility','hidden');});}
 wrap.addEventListener('pointermove',show);wrap.addEventListener('pointerleave',hide);
});
})();
"""


def _index(s: pd.Series | None) -> pd.Series | None:
    if s is None:
        return None
    s = pd.Series(s, dtype=float).dropna()
    if s.empty or not (s.iloc[0] > 0):
        return None
    return s / s.iloc[0] * 100.0


def _tile(label: str, value: str, delta: str = "") -> str:
    d = f'<div class="delta">{html.escape(delta)}</div>' if delta else ""
    return f'<div class="tile"><div class="label">{html.escape(label)}</div><div class="value">{html.escape(value)}</div>{d}</div>'


def _heat_table(equity: pd.Series) -> str:
    mr = monthly_returns(equity)
    if mr.empty:
        return '<p class="muted">Not enough data for monthly returns.</p>'
    finite = mr.to_numpy(dtype=float)
    finite = finite[np.isfinite(finite)]
    scale = max(0.05, float(np.nanpercentile(np.abs(finite), 95))) if len(finite) else 0.1
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    out = ['<div class="tbl-wrap"><table class="heat"><thead><tr><th class="l">Year</th>']
    out += [f"<th>{m}</th>" for m in months] + ["<th>Year</th></tr></thead><tbody>"]
    for year, row in mr.iterrows():
        out.append(f'<tr><td class="l">{year}</td>')
        for col in [*range(1, 13), "Year"]:
            v = row[col]
            if v is None or not math.isfinite(v):
                out.append('<td class="na">&middot;</td>')
                continue
            inten = min(1.0, abs(v) / scale)
            pct = round(inten * 85)
            var = "--pos" if v >= 0 else "--neg"
            cls = ' class="strong"' if pct >= 55 else ""
            out.append(
                f'<td{cls} style="background:color-mix(in oklab,var({var}) {pct}%,var(--mid))" '
                f'title="{year}-{col}: {v * 100:.2f}%">{v * 100:.1f}%</td>'
            )
        out.append("</tr>")
    out.append("</tbody></table></div>")
    out.append(
        '<p class="muted" style="margin:8px 0 0;font-size:12px">Blue = gain, red = loss; colour saturates at '
        f"&plusmn;{scale * 100:.0f}%. Monthly returns of the total portfolio.</p>"
    )
    return "".join(out)


def _metrics_table(result) -> str:
    cols = [
        ("CAGR", "cagr", "pct"),
        ("Max DD", "max_drawdown", "pct"),
        ("Sharpe", "sharpe", "num"),
        ("Sortino", "sortino", "num"),
        ("Calmar", "calmar", "num"),
        ("Exposure", "exposure", "pct0"),
        ("Trades", "num_round_trips", "int"),
        ("Win", "win_rate", "pct0"),
        ("PF", "profit_factor", "num"),
        ("Avg hold h", "avg_hold_hours", "num1"),
        ("Fees JPY", "fees_paid", "jpy"),
        ("Final JPY", "final_equity", "jpy"),
    ]
    fm = {
        "pct": _pct,
        "pct0": lambda x: _pct(x, 0),
        "num": _num,
        "num1": lambda x: _num(x, 1),
        "int": _int,
        "jpy": _jpy,
    }
    out = ['<div class="tbl-wrap"><table><thead><tr><th class="l">Name</th><th class="l">Detail</th><th class="l">Equity</th>']
    out += [f"<th>{html.escape(c[0])}</th>" for c in cols] + ["</tr></thead><tbody>"]
    rows = _rows(result)
    n_top = 1 + len(result.style_metrics)
    n_sl = len(result.sleeves)
    for i, r in enumerate(rows):
        bh = r["kind"] == "benchmark"
        cls = ' class="sep"' if i in (n_top, n_top + n_sl) else ""
        kind = "" if r["kind"] in ("total", "style", "benchmark") else r["kind"]
        out.append(
            f'<tr{cls}><td class="l">{html.escape(r["name"])}</td><td class="k">{html.escape(kind)}</td>'
            f'<td class="l">{_sparkline(r["equity"])}</td>'
        )
        for _, key, f in cols:
            v = r["m"].get(key, math.nan)
            if bh and key in ("num_round_trips", "win_rate", "profit_factor", "avg_hold_hours", "fees_paid"):
                out.append("<td>-</td>")
            else:
                out.append(f"<td>{fm[f](v)}</td>")
        out.append("</tr>")
    out.append("</tbody></table></div>")
    return "".join(out)


def write_html_report(result, path: str | Path, title: str = "Coinbot backtest") -> Path:
    """Write a single self-contained HTML report (inline SVG/CSS/JS) and return its path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    m = result.metrics

    # main equity chart: total vs styles vs BTC (or first symbol) buy & hold, indexed to 100
    eq_series: list[tuple[str, str, pd.Series]] = [("Total", "--s1", _index(result.equity))]
    if "conservative" in result.equity_by_style:
        eq_series.append(("Conservative", "--s2", _index(result.equity_by_style["conservative"])))
    if "aggressive" in result.equity_by_style:
        eq_series.append(("Aggressive", "--s3", _index(result.equity_by_style["aggressive"])))
    bench_sym = "btc_jpy" if "btc_jpy" in result.benchmarks else next(iter(result.benchmarks), None)
    if bench_sym is not None:
        eq_series.append((f"Buy & hold {bench_sym}", "--s4", _index(result.benchmarks[bench_sym])))
    eq_series = [s for s in eq_series if s[2] is not None]
    svg_lin, hover_eq = _line_chart("eq", eq_series, kind="index", log=False, area_first=False)
    svg_log, _ = _line_chart("eq", eq_series, kind="index", log=True, area_first=False)

    dd_series = [(name, var, -drawdown_series(s)) for name, var, s in eq_series]
    svg_dd, hover_dd = _line_chart("dd", dd_series, kind="pct", area_first=True, height=220)

    def legend(series: list[tuple[str, str, Any]]) -> str:
        return _legend([(n, v) for n, v, _ in series])

    tiles = "".join(
        [
            _tile("Final equity (JPY)", _jpy(m.get("final_equity")), f"from {result.capital:,.0f}"),
            _tile("Total return", _pct(m.get("total_return"))),
            _tile("CAGR", _pct(m.get("cagr"))),
            _tile("Max drawdown", _pct(m.get("max_drawdown")), f"longest {_num(m.get('max_dd_duration_days'), 0)} days"),
            _tile("Sharpe", _num(m.get("sharpe")), f"Sortino {_num(m.get('sortino'))}"),
            _tile("Round trips", _int(m.get("num_round_trips")), f"win rate {_pct(m.get('win_rate'), 0)}"),
        ]
    )
    if result.events:
        ev_html = '<ul class="events">' + "".join(f"<li>{html.escape(e)}</li>" for e in result.events) + "</ul>"
    else:
        ev_html = '<p class="muted">No risk events.</p>'
    period = (
        f"{result.start:%Y-%m-%d %H:%M} &rarr; {result.end:%Y-%m-%d %H:%M} UTC"
        if result.start is not None
        else ""
    )
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    doc = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(title)}</title><style>{_CSS}</style></head>
<body><main>
<h1>{html.escape(title)}</h1>
<p class="sub">{period} &middot; capital {result.capital:,.0f} JPY &middot; {len(result.sleeves)} sleeves &middot; generated {generated}</p>
<div class="tiles">{tiles}</div>
<section class="card">
<input class="scale" type="radio" name="scale" id="scale-lin" checked><input class="scale" type="radio" name="scale" id="scale-log">
<div class="head"><h2>Equity (start = 100)</h2>
<span class="toggle"><label for="scale-lin">Linear</label><label for="scale-log">Log</label></span></div>
{legend(eq_series)}
<div class="chart-wrap" data-hover="hover-eq"><div class="v-lin">{svg_lin}</div><div class="v-log">{svg_log}</div></div>
<script type="application/json" id="hover-eq">{json.dumps(hover_eq)}</script>
</section>
<section class="card"><h2>Drawdown from peak</h2>
{legend(dd_series)}
<div class="chart-wrap" data-hover="hover-dd">{svg_dd}</div>
<script type="application/json" id="hover-dd">{json.dumps(hover_dd)}</script>
</section>
<section class="card"><h2>Portfolio, styles, sleeves and benchmarks</h2>{_metrics_table(result)}
<p class="muted" style="margin:8px 0 0;font-size:12px">Ratios use daily returns (rf = 0, 365-day year). Buy &amp; hold
benchmarks are cost-free and scaled to the starting capital. Sleeves pay their own fees and slippage (no netting).</p></section>
<section class="card"><h2>Monthly returns</h2>{_heat_table(result.equity)}</section>
<section class="card"><h2>Risk events ({len(result.events)})</h2>{ev_html}</section>
<section class="card"><details><summary>Plain-text summary</summary><pre>{html.escape(summary_table(result))}</pre></details></section>
</main><script>{_JS}</script></body></html>
"""
    path.write_text(doc, encoding="utf-8")
    return path
