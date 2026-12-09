import io
import unittest
from datetime import date, datetime, timezone
from decimal import Decimal

from portfolio_analyzer.analysis_service import (
    AnalysisDataUnavailable,
    analyze_portfolio,
)
from portfolio_analyzer.fundamentals import (
    CompanyFundamentals,
    FundamentalsProvider,
    FundamentalsUnavailable,
)
from portfolio_analyzer.market_data import (
    FXRateHistory,
    FXRateProvider,
    MarketDataUnavailable,
    PriceBar,
    PriceHistory,
    PriceHistoryProvider,
)
from portfolio_analyzer.news import CompanyNews, NewsProvider, NewsUnavailable
from portfolio_analyzer.portfolio import parse_portfolio_csv


class FakePriceProvider(PriceHistoryProvider):
    def __init__(self, history: PriceHistory | None = None) -> None:
        self.history = history
        self.calls: list[tuple[str, str, str]] = []

    def get_price_history(
        self,
        symbol: str,
        *,
        period: str = "1y",
        interval: str = "1d",
    ) -> PriceHistory:
        self.calls.append((symbol, period, interval))
        if self.history is None:
            raise MarketDataUnavailable(f"No history for {symbol}.")
        return self.history


class UnusedFXProvider(FXRateProvider):
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, str, str]] = []

    def get_fx_rate_history(
        self,
        source_currency: str,
        target_currency: str,
        *,
        period: str = "1y",
        interval: str = "1d",
    ) -> FXRateHistory:
        self.calls.append((source_currency, target_currency, period, interval))
        raise AssertionError("No FX history should be requested for EUR holdings.")


class UnavailableFundamentalsProvider(FundamentalsProvider):
    def get_company_fundamentals(
        self,
        provider_symbol: str,
    ) -> CompanyFundamentals:
        raise FundamentalsUnavailable(f"No fundamentals for {provider_symbol}.")


class UnavailableNewsProvider(NewsProvider):
    def get_company_news(self, provider_symbol: str) -> CompanyNews:
        raise NewsUnavailable(f"No news for {provider_symbol}.")


def _portfolio():
    return parse_portfolio_csv(
        io.StringIO(
            "Symbol,Exchange,Quantity,AverageCostPerShare,Currency\n"
            "AAA,NYSE,2,50,EUR\n"
        )
    )


def _history() -> PriceHistory:
    return PriceHistory(
        symbol="AAA",
        bars=(
            PriceBar(date(2025, 1, 2), 100.0, 100.0),
            PriceBar(date(2025, 1, 3), 110.0, 110.0),
            PriceBar(date(2025, 1, 4), 99.0, 99.0),
        ),
        source="test",
        fetched_at=datetime(2025, 1, 5, tzinfo=timezone.utc),
    )


class AnalysisServiceTests(unittest.TestCase):
    def test_builds_complete_result_from_one_snapshot(self) -> None:
        price_provider = FakePriceProvider(_history())
        fx_provider = UnusedFXProvider()
        portfolio = _portfolio()

        result = analyze_portfolio(
            portfolio,
            base_currency="EUR",
            provider_symbols={("AAA", "NYSE"): "AAA"},
            price_provider=price_provider,
            fx_provider=fx_provider,
        )

        self.assertEqual(price_provider.calls, [("AAA", "1y", "1d")])
        self.assertEqual(fx_provider.calls, [])
        self.assertEqual(result.valuation.total_market_value_base, Decimal("198.0"))
        self.assertEqual(result.valuation.holdings[0].cost_basis_local, Decimal("100"))
        self.assertEqual(result.risk.observations, 2)
        self.assertEqual(result.risk.holdings[0].symbol, "AAA")
        self.assertIs(result.snapshot.portfolio, portfolio)

    def test_exposes_snapshot_when_required_market_data_is_unavailable(self) -> None:
        fx_provider = UnusedFXProvider()
        with self.assertRaises(AnalysisDataUnavailable) as context:
            analyze_portfolio(
                _portfolio(),
                base_currency="EUR",
                provider_symbols={("AAA", "NYSE"): "AAA"},
                price_provider=FakePriceProvider(),
                fx_provider=fx_provider,
            )

        error = context.exception
        self.assertEqual(len(error.snapshot.issues), 1)
        self.assertEqual(error.snapshot.issues[0].data_kind, "price_history")
        self.assertIn("AAA", str(error))
        self.assertNotIn(("AAA", "NYSE"), error.snapshot.price_histories)
        self.assertEqual(fx_provider.calls, [])

    def test_fundamentals_unavailability_does_not_block_portfolio_analytics(self) -> None:
        result = analyze_portfolio(
            _portfolio(),
            base_currency="EUR",
            provider_symbols={("AAA", "NYSE"): "AAA"},
            price_provider=FakePriceProvider(_history()),
            fx_provider=UnusedFXProvider(),
            fundamentals_provider=UnavailableFundamentalsProvider(),
        )

        self.assertEqual(result.risk.observations, 2)
        self.assertEqual(len(result.snapshot.issues), 1)
        self.assertEqual(result.snapshot.issues[0].data_kind, "fundamentals")
        self.assertEqual(result.snapshot.issues[0].identifier, "AAA/NYSE (AAA)")

    def test_news_unavailability_does_not_block_portfolio_analytics(self) -> None:
        result = analyze_portfolio(
            _portfolio(),
            base_currency="EUR",
            provider_symbols={("AAA", "NYSE"): "AAA"},
            price_provider=FakePriceProvider(_history()),
            fx_provider=UnusedFXProvider(),
            news_provider=UnavailableNewsProvider(),
        )

        self.assertEqual(result.risk.observations, 2)
        self.assertEqual(len(result.snapshot.issues), 1)
        self.assertEqual(result.snapshot.issues[0].data_kind, "news")
        self.assertEqual(result.snapshot.issues[0].identifier, "AAA/NYSE (AAA)")

if __name__ == "__main__":
    unittest.main()
