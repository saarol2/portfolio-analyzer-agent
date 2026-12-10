"""PNG charts for the benchmark comparison, drawn by the application.

The daily series never passes through the language model: the benchmark tool
queues it on the data service and the application renders it after the turn.
Uses matplotlib's object API with the Agg canvas, so it needs no display and
leaves no global pyplot state behind.
"""

import re
from dataclasses import dataclass
from pathlib import Path

import matplotlib.dates as mdates
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from .analytics.benchmark import BenchmarkChartData
from .dates import FINNISH_DATE_FORMAT, format_period_fi

# Categorical slots 1 and 2 of the reference palette (validated: CVD and
# normal-vision separation pass; orange is below 3:1 on white, so the chart
# also carries a legend and end-of-line value labels).
PORTFOLIO_COLOR = "#257de0"
BENCHMARK_COLOR = "#f47230"
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"

ESTIMATE_CAVEAT = (
    "Portfolio = estimate from current holdings at current weights, "
    "not actual historical performance."
)
PRICE_ONLY_CAVEAT = "This benchmark is a price index and excludes dividends."


class ChartDataError(ValueError):
    """Raised when there is too little (or inconsistent) history to draw."""


@dataclass(frozen=True)
class ChartFile:
    path: Path
    caption: str


def benchmark_caption(chart: BenchmarkChartData) -> str:
    dates = chart.series.dates
    return (
        f"{chart.benchmark_name} ({chart.benchmark_symbol}), "
        f"{format_period_fi(dates[0], dates[-1])}, {len(dates)} trading days, "
        f"{chart.base_currency}"
    )


def build_benchmark_figure(chart: BenchmarkChartData) -> Figure:
    """Rebased performance (top) and drawdown (bottom), x axis in DD.MM.YYYY."""
    series = chart.series
    length = len(series.dates)
    if length < 2:
        raise ChartDataError(
            f"Need at least two dates to draw a chart, got {length}."
        )
    if not (
        length
        == len(series.portfolio_index)
        == len(series.benchmark_index)
        == len(series.portfolio_drawdown_percent)
        == len(series.benchmark_drawdown_percent)
    ):
        raise ChartDataError("Chart series have different lengths.")

    figure = Figure(figsize=(10, 7), dpi=150, facecolor="white")
    FigureCanvasAgg(figure)
    top, bottom = figure.subplots(
        2, 1, sharex=True, gridspec_kw={"height_ratios": [3, 2], "hspace": 0.12}
    )
    dates = list(series.dates)

    top.plot(dates, series.portfolio_index, color=PORTFOLIO_COLOR, linewidth=2,
             label="Portfolio (estimate)")
    top.plot(dates, series.benchmark_index, color=BENCHMARK_COLOR, linewidth=2,
             label=f"{chart.benchmark_name} ({chart.benchmark_symbol})")
    top.axhline(100, color=TEXT_SECONDARY, linewidth=0.8, linestyle=(0, (4, 3)))
    top.set_ylabel("Rebased to 100 at start")
    portfolio_higher = series.portfolio_index[-1] >= series.benchmark_index[-1]
    for values, color, dy in (  # nudge apart so close end values stay legible
        (series.portfolio_index, PORTFOLIO_COLOR, 6 if portfolio_higher else -6),
        (series.benchmark_index, BENCHMARK_COLOR, -6 if portfolio_higher else 6),
    ):
        top.plot(dates[-1], values[-1], marker="o", markersize=7, color=color,
                 markeredgecolor="white", markeredgewidth=2, linestyle="none")
        top.annotate(f"{values[-1]:.1f}", (dates[-1], values[-1]), xytext=(8, dy),
                     textcoords="offset points", va="center", color=TEXT_PRIMARY,
                     fontsize=9)
    top.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=TEXT_PRIMARY)

    # Shade only the portfolio: two overlapping translucent fills blend into mud.
    bottom.fill_between(
        dates, series.portfolio_drawdown_percent, 0,
        color=PORTFOLIO_COLOR, alpha=0.12, linewidth=0,
    )
    bottom.plot(dates, series.portfolio_drawdown_percent, color=PORTFOLIO_COLOR, linewidth=1.6)
    bottom.plot(dates, series.benchmark_drawdown_percent, color=BENCHMARK_COLOR, linewidth=1.6)
    bottom.axhline(0, color=TEXT_SECONDARY, linewidth=0.8)
    bottom.set_ylabel("Drawdown from peak (%)")
    bottom.set_ylim(top=1)

    bottom.xaxis.set_major_locator(mdates.AutoDateLocator(maxticks=7))
    bottom.xaxis.set_major_formatter(mdates.DateFormatter(FINNISH_DATE_FORMAT))
    for axes in (top, bottom):
        axes.set_facecolor("white")
        axes.grid(axis="y", color=GRID, linewidth=0.8)
        axes.set_axisbelow(True)
        for side in ("top", "right"):
            axes.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            axes.spines[side].set_color(GRID)
        axes.tick_params(colors=TEXT_SECONDARY, labelsize=9)
        axes.yaxis.label.set_color(TEXT_SECONDARY)
        axes.yaxis.label.set_size(9)

    figure.suptitle(
        f"Portfolio estimate vs {chart.benchmark_name}: rebased performance and drawdown",
        x=0.065, ha="left", fontsize=13, color=TEXT_PRIMARY, y=0.975,
    )
    figure.text(
        0.065, 0.925,
        f"{benchmark_caption(chart)}",
        ha="left", fontsize=9, color=TEXT_SECONDARY,
    )
    caveat = ESTIMATE_CAVEAT + ("" if chart.total_return else " " + PRICE_ONLY_CAVEAT)
    figure.text(0.065, 0.015, caveat, ha="left", fontsize=8, color=TEXT_SECONDARY)
    figure.subplots_adjust(left=0.09, right=0.93, top=0.89, bottom=0.09)
    return figure


def render_benchmark_chart(chart: BenchmarkChartData, directory: Path) -> ChartFile:
    """Draw the comparison into one PNG in ``directory``."""
    figure = build_benchmark_figure(chart)
    series = chart.series
    directory.mkdir(parents=True, exist_ok=True)
    safe_symbol = re.sub(r"[^A-Za-z0-9]+", "", chart.benchmark_symbol)
    path = directory / (
        f"benchmark_{safe_symbol}_{chart.period}_{series.dates[-1].isoformat()}.png"
    )
    figure.savefig(path, facecolor="white")
    return ChartFile(path=path, caption=benchmark_caption(chart))
