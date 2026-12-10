"""Benchmark registry (verified Yahoo Finance symbols) and comparison periods.

Yahoo's "Adj Close" (requested with auto_adjust=False) is dividend-adjusted for
funds and ETFs, so an ETF benchmark's adjusted series is a total-return proxy
(dividends reinvested). Plain index tickers such as ^GSPC have Adj Close equal
to Close: they are PRICE return only. Each benchmark records which it is so the
comparison can say so; the symbols below were checked against live data.
"""

from dataclasses import dataclass

from .market_data import FXRateHistory, PriceHistory


@dataclass(frozen=True)
class Benchmark:
    key: str
    name: str
    symbol: str  # Yahoo Finance ticker
    currency: str  # quote currency of the ticker
    total_return: bool  # True when the adjusted series includes dividends
    description: str


BENCHMARKS: dict[str, Benchmark] = {
    b.key: b
    for b in (
        Benchmark(
            "sp500", "S&P 500", "SPY", "USD", True,
            "SPDR S&P 500 ETF (SPY); adjusted close includes dividends.",
        ),
        Benchmark(
            "nasdaq100", "Nasdaq-100", "QQQ", "USD", True,
            "Invesco QQQ Trust; adjusted close includes dividends.",
        ),
        Benchmark(
            "msci_world", "MSCI World", "URTH", "USD", True,
            "iShares MSCI World ETF (URTH); adjusted close includes dividends.",
        ),
        Benchmark(
            "msci_europe", "MSCI Europe", "IMEU.AS", "EUR", True,
            "iShares Core MSCI Europe UCITS ETF EUR (Dist); adjusted close "
            "includes dividends.",
        ),
        Benchmark(
            "omxh25", "OMX Helsinki 25", "^OMXH25", "EUR", False,
            "OMX Helsinki 25 price index. Yahoo has no total-return series for "
            "it, so dividends are excluded; see omx_helsinki_gi.",
        ),
        Benchmark(
            "omx_helsinki_gi", "OMX Helsinki GI (all-share, total return)",
            "^OMXHGI", "EUR", True,
            "OMX Helsinki gross index (dividends reinvested). Covers all listed "
            "Helsinki shares, not only the 25 largest, but is the closest "
            "total-return Helsinki series Yahoo offers.",
        ),
    )
}

# Yahoo period -> approximate calendar days, used only to detect short histories.
PERIOD_DAYS = {"1mo": 30, "3mo": 91, "6mo": 182, "1y": 365, "5y": 1826}
_PERIOD_ALIASES = {
    "1m": "1mo", "1mo": "1mo", "1 month": "1mo", "1month": "1mo", "month": "1mo",
    "3m": "3mo", "3mo": "3mo", "3 months": "3mo", "3months": "3mo",
    "6m": "6mo", "6mo": "6mo", "6 months": "6mo", "6months": "6mo",
    "1y": "1y", "1 year": "1y", "1year": "1y", "year": "1y", "12m": "1y", "12mo": "1y",
    "5y": "5y", "5 years": "5y", "5years": "5y", "5 year": "5y",
}


class BenchmarkError(ValueError):
    """Raised for an unknown benchmark or an unsupported comparison period."""


@dataclass(frozen=True)
class BenchmarkData:
    benchmark: Benchmark
    price_history: PriceHistory
    fx_history: FXRateHistory | None  # benchmark currency -> base; None if same


def resolve_benchmark(text: str) -> Benchmark:
    wanted = text.strip().casefold()
    for benchmark in BENCHMARKS.values():
        if wanted in (
            benchmark.key.casefold(),
            benchmark.name.casefold(),
            benchmark.symbol.casefold(),
        ):
            return benchmark
    raise BenchmarkError(
        f"Unknown benchmark {text!r}. Available: "
        + ", ".join(f"{b.key} ({b.name})" for b in BENCHMARKS.values())
        + "."
    )


def normalize_period(text: str) -> str:
    period = _PERIOD_ALIASES.get(text.strip().casefold())
    if period is None:
        raise BenchmarkError(
            f"Unsupported period {text!r}. Use one of: {', '.join(PERIOD_DAYS)}."
        )
    return period
