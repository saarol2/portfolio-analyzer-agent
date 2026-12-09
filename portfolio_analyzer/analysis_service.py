"""Deterministic orchestration for preparing portfolio analysis results."""

from dataclasses import dataclass
from typing import Mapping

from .analytics import (
    PortfolioRisk,
    PortfolioValuation,
    calculate_risk,
    calculate_valuation,
)
from .fundamentals import FundamentalsProvider
from .market_data import FXRateProvider, PriceHistoryProvider
from .news import NewsProvider
from .portfolio import Portfolio
from .snapshot import AnalysisSnapshot, HoldingKey, build_analysis_snapshot


@dataclass(frozen=True)
class AnalysisResult:
    snapshot: AnalysisSnapshot
    valuation: PortfolioValuation
    risk: PortfolioRisk


class AnalysisDataUnavailable(RuntimeError):
    """Raised when required provider data is unavailable for full analysis."""

    def __init__(self, snapshot: AnalysisSnapshot) -> None:
        self.snapshot = snapshot
        details = "; ".join(
            f"{issue.data_kind} {issue.identifier}: {issue.message}"
            for issue in snapshot.issues
        )
        super().__init__(
            "Cannot calculate complete portfolio analytics because required "
            f"market data is unavailable: {details}"
        )


def analyze_portfolio(
    portfolio: Portfolio,
    *,
    base_currency: str,
    provider_symbols: Mapping[HoldingKey, str],
    price_provider: PriceHistoryProvider,
    fx_provider: FXRateProvider,
    fundamentals_provider: FundamentalsProvider | None = None,
    news_provider: NewsProvider | None = None,
    period: str = "1y",
    interval: str = "1d",
) -> AnalysisResult:
    """Fetch shared portfolio data, then calculate valuation and historical risk."""
    snapshot = build_analysis_snapshot(
        portfolio,
        base_currency=base_currency,
        provider_symbols=provider_symbols,
        price_provider=price_provider,
        fx_provider=fx_provider,
        fundamentals_provider=fundamentals_provider,
        news_provider=news_provider,
        period=period,
        interval=interval,
    )
    if any(
        issue.data_kind in ("price_history", "fx_history")
        for issue in snapshot.issues
    ):
        raise AnalysisDataUnavailable(snapshot)

    valuation = calculate_valuation(
        snapshot.portfolio,
        snapshot.price_histories,
        snapshot.current_fx_rates_to_base,
        base_currency=snapshot.base_currency,
    )
    risk = calculate_risk(
        snapshot.portfolio,
        valuation,
        snapshot.price_histories,
        snapshot.dated_fx_rates_to_base,
    )
    return AnalysisResult(snapshot=snapshot, valuation=valuation, risk=risk)
