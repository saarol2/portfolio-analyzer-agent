"""Deterministic comparison of a portfolio estimate with a benchmark."""

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Mapping

import numpy as np

from ..data.market_data import PriceHistory
from ..data.portfolio import Portfolio
from .metrics import (
    FXRate,
    HoldingKey,
    PortfolioAnalyticsError,
    PortfolioValuation,
    _annualized_volatility,
    _holding_key,
    _maximum_drawdown_from_returns,
    adjusted_prices_in_base,
)

# A requested period may legitimately start a few days before the first
# trading day (weekends, holidays); a later start means a short history.
START_TOLERANCE = timedelta(days=7)
# A trading day with no FX quote (e.g. Easter Monday) uses the latest earlier
# rate if it is at most this many calendar days old; older gaps are errors.
MAX_FX_GAP_DAYS = 5
MIN_OBSERVATIONS_FOR_VOLATILITY = 15
EXCLUDED_DATES_WARNING_SHARE = 0.10


@dataclass(frozen=True)
class SeriesPerformance:
    cumulative_return_percent: float
    annualized_volatility_percent: float | None
    maximum_drawdown_percent: float | None


@dataclass(frozen=True)
class PerformanceSeries:
    """Daily history behind a comparison; kept out of the LLM's context.

    One entry per shared trading day, so ``len(dates)`` is the number of
    trading days compared (the number of returns plus one).
    """

    dates: tuple[date, ...]
    portfolio_index: tuple[float, ...]  # rebased to 100 on the first date
    benchmark_index: tuple[float, ...]
    portfolio_drawdown_percent: tuple[float, ...]
    benchmark_drawdown_percent: tuple[float, ...]


@dataclass(frozen=True)
class BenchmarkComparison:
    base_currency: str
    methodology: str
    start_date: date
    end_date: date
    observations: int
    portfolio: SeriesPerformance
    benchmark: SeriesPerformance
    relative_return_percentage_points: float  # portfolio minus benchmark
    series: PerformanceSeries
    warnings: tuple[str, ...]

    @property
    def trading_days(self) -> int:
        return len(self.series.dates)


@dataclass(frozen=True)
class BenchmarkChartData:
    """Everything the application needs to draw one comparison."""

    benchmark_name: str
    benchmark_symbol: str
    total_return: bool
    period: str
    base_currency: str
    series: PerformanceSeries


def calculate_benchmark_comparison(
    portfolio: Portfolio,
    valuation: PortfolioValuation,
    price_histories: Mapping[HoldingKey, PriceHistory],
    fx_rates_by_date: Mapping[str, Mapping[date, FXRate]],
    benchmark_history: PriceHistory,
    benchmark_currency: str,
    benchmark_fx_by_date: Mapping[date, FXRate] | None,
    *,
    period_days: int,
) -> BenchmarkComparison:
    """Compare today's holdings, held at today's weights, with a benchmark.

    Both series use dividend-adjusted closes converted to the base currency with
    dated FX, are restricted to the dates on which every holding and the
    benchmark have a price, and compound daily returns between those dates.
    The portfolio return applies current market-value weights (rebalanced to
    them each day, as in calculate_risk), so it is an estimate based on current
    holdings, not the account's actual historical performance.
    """
    base_currency = valuation.base_currency
    holdings = {_holding_key(h): h for h in portfolio.holdings}
    weights_by_key = {_holding_key(h): h for h in valuation.holdings}
    if set(holdings) != set(weights_by_key):
        raise PortfolioAnalyticsError(
            "Valuation holdings do not match the supplied portfolio."
        )

    holding_prices: dict[HoldingKey, dict[date, float]] = {}
    fx_fill_counts: dict[str, int] = {}
    for key, holding in holdings.items():
        history = price_histories.get(key)
        if history is None or not history.bars:
            raise PortfolioAnalyticsError(
                f"Missing price history for {holding.symbol}/{holding.exchange}."
            )
        filled: list[date] = []
        holding_prices[key] = adjusted_prices_in_base(
            holding.symbol,
            holding.currency,
            history,
            fx_rates_by_date.get(holding.currency),
            base_currency,
            max_fx_gap_days=MAX_FX_GAP_DAYS,
            fx_filled_dates=filled,
        )
        if filled:
            fx_fill_counts[holding.symbol] = len(filled)

    if not benchmark_history.bars:
        raise PortfolioAnalyticsError(
            f"Price history for benchmark {benchmark_history.symbol} is empty."
        )
    filled_benchmark: list[date] = []
    benchmark_prices = adjusted_prices_in_base(
        benchmark_history.symbol,
        benchmark_currency,
        benchmark_history,
        benchmark_fx_by_date,
        base_currency,
        max_fx_gap_days=MAX_FX_GAP_DAYS,
        fx_filled_dates=filled_benchmark,
    )
    if filled_benchmark:
        fx_fill_counts[benchmark_history.symbol] = len(filled_benchmark)

    portfolio_dates = set.intersection(*(set(p) for p in holding_prices.values()))
    shared = sorted(portfolio_dates & set(benchmark_prices))
    if len(shared) < 2:
        raise PortfolioAnalyticsError(
            "Fewer than two dates have a price for every holding and the "
            f"benchmark {benchmark_history.symbol}; cannot compare returns."
        )

    weights = {
        key: float(weights_by_key[key].market_value_base / valuation.total_market_value_base)
        for key in holdings
    }
    portfolio_returns: list[float] = []
    benchmark_returns: list[float] = []
    for previous, current in zip(shared, shared[1:]):
        portfolio_returns.append(
            sum(
                weights[key] * (holding_prices[key][current] / holding_prices[key][previous] - 1)
                for key in holdings
            )
        )
        benchmark_returns.append(benchmark_prices[current] / benchmark_prices[previous] - 1)

    portfolio_result = _performance(portfolio_returns)
    benchmark_result = _performance(benchmark_returns)

    warnings: list[str] = []
    if fx_fill_counts:
        details = ", ".join(f"{name} {count}" for name, count in fx_fill_counts.items())
        warnings.append(
            "No FX quote existed on some trading days (FX holidays); the most "
            f"recent earlier rate (at most {MAX_FX_GAP_DAYS} days old) was used "
            f"for: {details} day(s)."
        )
    expected_start = shared[-1] - timedelta(days=period_days)
    if shared[0] > expected_start + START_TOLERANCE:
        warnings.append(
            f"The shared history starts {shared[0]}, later than the requested "
            f"period implies (about {expected_start}); at least one holding or "
            "the benchmark has a shorter history, so the comparison covers less "
            "than the requested period."
        )
    benchmark_left_out = len(benchmark_prices) - len(shared)
    portfolio_left_out = len(portfolio_dates) - len(shared)
    if (
        benchmark_left_out / len(benchmark_prices) > EXCLUDED_DATES_WARNING_SHARE
        or portfolio_left_out / len(portfolio_dates) > EXCLUDED_DATES_WARNING_SHARE
    ):
        warnings.append(
            "Some dates were left out because the benchmark and every holding "
            "did not all have a price that day (different exchange holidays or "
            f"missing data): {benchmark_left_out} of {len(benchmark_prices)} "
            f"benchmark dates and {portfolio_left_out} of {len(portfolio_dates)} "
            "dates shared by all holdings. Returns are compounded between the "
            "remaining shared dates."
        )
    if len(portfolio_returns) < MIN_OBSERVATIONS_FOR_VOLATILITY:
        warnings.append(
            f"Only {len(portfolio_returns)} return observations; volatility is "
            "unreliable over so few days."
        )

    return BenchmarkComparison(
        base_currency=base_currency,
        methodology=(
            "Estimate from CURRENT holdings at CURRENT market-value weights "
            "(rebalanced daily), using dividend-adjusted closes converted to "
            f"{base_currency} with dated FX, on dates shared with the benchmark. "
            "Not the account's actual historical performance."
        ),
        start_date=shared[0],
        end_date=shared[-1],
        observations=len(portfolio_returns),
        portfolio=portfolio_result,
        benchmark=benchmark_result,
        relative_return_percentage_points=(
            portfolio_result.cumulative_return_percent
            - benchmark_result.cumulative_return_percent
        ),
        series=_series(shared, portfolio_returns, benchmark_returns),
        warnings=tuple(warnings),
    )


def _growth(returns: list[float]) -> np.ndarray:
    """Value of 100 invested at the start, after each shared date."""
    return 100 * np.concatenate(([1.0], np.cumprod(1 + np.array(returns, dtype=float))))


def _drawdown_percent(growth: np.ndarray) -> np.ndarray:
    return (growth / np.maximum.accumulate(growth) - 1) * 100


def _series(
    dates: list[date], portfolio_returns: list[float], benchmark_returns: list[float]
) -> PerformanceSeries:
    portfolio_growth = _growth(portfolio_returns)
    benchmark_growth = _growth(benchmark_returns)
    return PerformanceSeries(
        dates=tuple(dates),
        portfolio_index=tuple(float(v) for v in portfolio_growth),
        benchmark_index=tuple(float(v) for v in benchmark_growth),
        portfolio_drawdown_percent=tuple(float(v) for v in _drawdown_percent(portfolio_growth)),
        benchmark_drawdown_percent=tuple(float(v) for v in _drawdown_percent(benchmark_growth)),
    )


def _performance(returns: list[float]) -> SeriesPerformance:
    cumulative = float(np.prod(1 + np.array(returns, dtype=float)) - 1)
    return SeriesPerformance(
        cumulative_return_percent=cumulative * 100,
        annualized_volatility_percent=_annualized_volatility(returns),
        maximum_drawdown_percent=_maximum_drawdown_from_returns(returns),
    )
