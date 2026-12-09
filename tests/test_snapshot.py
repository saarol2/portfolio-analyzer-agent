import io
import unittest
from datetime import date, datetime, timezone
from decimal import Decimal

from portfolio_analyzer.analytics import calculate_risk, calculate_valuation
from portfolio_analyzer.fundamentals import (
    CompanyFundamentals,
    FundamentalsUnavailable,
)
from portfolio_analyzer.market_data import (
    FXRateBar,
    FXRateHistory,
    MarketDataUnavailable,
    PriceBar,
    PriceHistory,
)
from portfolio_analyzer.news import (
    CompanyNews,
    NewsArticle,
    NewsUnavailable,
)
from portfolio_analyzer.portfolio import parse_portfolio_csv
from portfolio_analyzer.snapshot import (
    SnapshotInputError,
    build_analysis_snapshot,
)


class FakePriceProvider:
    def __init__(
        self,
        histories: dict[str, PriceHistory],
        failures: dict[str, Exception] | None = None,
    ) -> None:
        self.histories = histories
        self.failures = failures or {}
        self.calls: list[str] = []

    def get_price_history(
        self,
        symbol: str,
        *,
        period: str = "1y",
        interval: str = "1d",
    ) -> PriceHistory:
        self.calls.append(symbol)
        if symbol in self.failures:
            raise self.failures[symbol]
        return self.histories[symbol]


class FakeFXProvider:
    def __init__(
        self,
        histories: dict[tuple[str, str], FXRateHistory],
        failures: dict[tuple[str, str], Exception] | None = None,
    ) -> None:
        self.histories = histories
        self.failures = failures or {}
        self.calls: list[tuple[str, str]] = []

    def get_fx_rate_history(
        self,
        source_currency: str,
        target_currency: str,
        *,
        period: str = "1y",
        interval: str = "1d",
    ) -> FXRateHistory:
        pair = (source_currency, target_currency)
        self.calls.append(pair)
        if pair in self.failures:
            raise self.failures[pair]
        return self.histories[pair]


class FakeFundamentalsProvider:
    def __init__(
        self,
        fundamentals: dict[str, CompanyFundamentals],
        failures: dict[str, Exception] | None = None,
    ) -> None:
        self.fundamentals = fundamentals
        self.failures = failures or {}
        self.calls: list[str] = []

    def get_company_fundamentals(self, provider_symbol: str) -> CompanyFundamentals:
        self.calls.append(provider_symbol)
        if provider_symbol in self.failures:
            raise self.failures[provider_symbol]
        return self.fundamentals[provider_symbol]


class FakeNewsProvider:
    def __init__(
        self,
        news: dict[str, CompanyNews],
        failures: dict[str, Exception] | None = None,
    ) -> None:
        self.news = news
        self.failures = failures or {}
        self.calls: list[str] = []

    def get_company_news(self, provider_symbol: str) -> CompanyNews:
        self.calls.append(provider_symbol)
        if provider_symbol in self.failures:
            raise self.failures[provider_symbol]
        return self.news[provider_symbol]


def _portfolio(rows: str):
    return parse_portfolio_csv(
        io.StringIO(
            "Symbol,Exchange,Quantity,AverageCostPerShare,Currency\n" + rows
        )
    )


def _price_history(symbol: str, values: tuple[float, ...]) -> PriceHistory:
    bars = tuple(
        PriceBar(
            date=date(2025, 1, 2 + index),
            close=value,
            adjusted_close=value,
        )
        for index, value in enumerate(values)
    )
    return PriceHistory(
        symbol=symbol,
        bars=bars,
        source="test",
        fetched_at=datetime(2025, 1, 5, tzinfo=timezone.utc),
    )


def _fx_history(source: str, target: str, rates: tuple[float, ...]) -> FXRateHistory:
    bars = tuple(
        FXRateBar(date=date(2025, 1, 2 + index), rate=rate)
        for index, rate in enumerate(rates)
    )
    return FXRateHistory(
        source_currency=source,
        target_currency=target,
        bars=bars,
        source="test",
        fetched_at=datetime(2025, 1, 5, tzinfo=timezone.utc),
    )


def _fundamentals(symbol: str) -> CompanyFundamentals:
    return CompanyFundamentals(
        provider_symbol=symbol,
        company_name=None,
        sector=None,
        industry=None,
        quote_currency=None,
        financial_currency=None,
        metrics={},
        source="test",
        fetched_at=datetime(2025, 1, 5, tzinfo=timezone.utc),
    )


def _company_news(symbol: str) -> CompanyNews:
    return CompanyNews(
        provider_symbol=symbol,
        articles=(
            NewsArticle(
                article_id=f"{symbol}:article-1",
                provider_symbol=symbol,
                title="A company update",
                summary=None,
                publisher="Test source",
                published_at=datetime(2025, 1, 5, tzinfo=timezone.utc),
                url="https://example.test/article",
            ),
        ),
        source="test",
        fetched_at=datetime(2025, 1, 5, tzinfo=timezone.utc),
    )


class AnalysisSnapshotTests(unittest.TestCase):
    def test_fetches_unique_symbols_and_currencies_once_and_shares_results(self) -> None:
        portfolio = _portfolio(
            "AAA,NYSE,1,10,USD\n"
            "BBB,NASDAQ,2,20,USD\n"
            "CCC,LSE,1,30,EUR\n"
        )
        shared_history = _price_history("YAHOO:AAA", (10, 11, 12))
        price_provider = FakePriceProvider(
            {
                "YAHOO:AAA": shared_history,
                "CCC.L": _price_history("CCC.L", (30, 31, 32)),
            }
        )
        fx_provider = FakeFXProvider(
            {("USD", "EUR"): _fx_history("USD", "EUR", (0.90, 0.91, 0.92))}
        )

        snapshot = build_analysis_snapshot(
            portfolio,
            base_currency="eur",
            provider_symbols={
                ("AAA", "NYSE"): "YAHOO:AAA",
                ("BBB", "NASDAQ"): "YAHOO:AAA",
                ("CCC", "LSE"): "CCC.L",
            },
            price_provider=price_provider,
            fx_provider=fx_provider,
        )

        self.assertEqual(price_provider.calls, ["YAHOO:AAA", "CCC.L"])
        self.assertEqual(fx_provider.calls, [("USD", "EUR")])
        self.assertIs(
            snapshot.price_histories[("AAA", "NYSE")],
            snapshot.price_histories[("BBB", "NASDAQ")],
        )
        self.assertEqual(snapshot.base_currency, "EUR")
        self.assertEqual(
            snapshot.current_fx_rates_to_base["USD"], Decimal("0.92")
        )
        self.assertEqual(
            snapshot.dated_fx_rates_to_base["USD"][date(2025, 1, 3)],
            Decimal("0.91"),
        )
        with self.assertRaises(TypeError):
            snapshot.price_histories[("AAA", "NYSE")] = shared_history
        with self.assertRaises(TypeError):
            snapshot.dated_fx_rates_to_base["USD"][date(2025, 1, 3)] = Decimal("1")

    def test_fetches_shared_fundamentals_once_and_assigns_them_to_each_holding(self) -> None:
        portfolio = _portfolio(
            "AAA,NYSE,1,10,EUR\n"
            "BBB,NASDAQ,1,20,EUR\n"
        )
        shared_fundamentals = _fundamentals("SHARED")
        fundamentals_provider = FakeFundamentalsProvider(
            {"SHARED": shared_fundamentals}
        )
        snapshot = build_analysis_snapshot(
            portfolio,
            base_currency="EUR",
            provider_symbols={
                ("AAA", "NYSE"): "SHARED",
                ("BBB", "NASDAQ"): "SHARED",
            },
            price_provider=FakePriceProvider(
                {"SHARED": _price_history("SHARED", (10, 11, 12))}
            ),
            fx_provider=FakeFXProvider({}),
            fundamentals_provider=fundamentals_provider,
        )

        self.assertEqual(fundamentals_provider.calls, ["SHARED"])
        self.assertIs(
            snapshot.fundamentals[("AAA", "NYSE")],
            snapshot.fundamentals[("BBB", "NASDAQ")],
        )
        self.assertIs(
            snapshot.fundamentals[("AAA", "NYSE")],
            shared_fundamentals,
        )

    def test_records_unavailable_fundamentals_as_nonfatal_issue(self) -> None:
        portfolio = _portfolio("AAA,NYSE,1,10,EUR\n")
        snapshot = build_analysis_snapshot(
            portfolio,
            base_currency="EUR",
            provider_symbols={("AAA", "NYSE"): "AAA"},
            price_provider=FakePriceProvider(
                {"AAA": _price_history("AAA", (10, 11, 12))}
            ),
            fx_provider=FakeFXProvider({}),
            fundamentals_provider=FakeFundamentalsProvider(
                {},
                failures={"AAA": FundamentalsUnavailable("no fundamentals")},
            ),
        )

        self.assertEqual(snapshot.fundamentals, {})
        self.assertEqual(len(snapshot.issues), 1)
        self.assertEqual(snapshot.issues[0].data_kind, "fundamentals")
        self.assertEqual(snapshot.issues[0].message, "no fundamentals")

    def test_fetches_shared_news_once_and_assigns_it_to_each_holding(self) -> None:
        portfolio = _portfolio(
            "AAA,NYSE,1,10,EUR\n"
            "BBB,NASDAQ,1,20,EUR\n"
        )
        shared_news = _company_news("SHARED")
        news_provider = FakeNewsProvider({"SHARED": shared_news})
        snapshot = build_analysis_snapshot(
            portfolio,
            base_currency="EUR",
            provider_symbols={
                ("AAA", "NYSE"): "SHARED",
                ("BBB", "NASDAQ"): "SHARED",
            },
            price_provider=FakePriceProvider(
                {"SHARED": _price_history("SHARED", (10, 11, 12))}
            ),
            fx_provider=FakeFXProvider({}),
            news_provider=news_provider,
        )

        self.assertEqual(news_provider.calls, ["SHARED"])
        self.assertIs(
            snapshot.news[("AAA", "NYSE")],
            snapshot.news[("BBB", "NASDAQ")],
        )
        self.assertIs(snapshot.news[("AAA", "NYSE")], shared_news)

    def test_records_unavailable_news_as_an_explicit_optional_issue(self) -> None:
        portfolio = _portfolio("AAA,NYSE,1,10,EUR\n")
        snapshot = build_analysis_snapshot(
            portfolio,
            base_currency="EUR",
            provider_symbols={("AAA", "NYSE"): "AAA"},
            price_provider=FakePriceProvider(
                {"AAA": _price_history("AAA", (10, 11, 12))}
            ),
            fx_provider=FakeFXProvider({}),
            news_provider=FakeNewsProvider(
                {},
                failures={"AAA": NewsUnavailable("no recent articles")},
            ),
        )

        self.assertEqual(snapshot.news, {})
        self.assertEqual(len(snapshot.issues), 1)
        self.assertEqual(snapshot.issues[0].data_kind, "news")
        self.assertEqual(snapshot.issues[0].message, "no recent articles")

    def test_snapshot_inputs_can_feed_valuation_and_risk_calculations(self) -> None:
        portfolio = _portfolio("AAA,NASDAQ,2,9,USD\n")
        price_provider = FakePriceProvider(
            {"AAA": _price_history("AAA", (10, 11, 12))}
        )
        fx_provider = FakeFXProvider(
            {("USD", "EUR"): _fx_history("USD", "EUR", (0.90, 0.91, 0.92))}
        )

        snapshot = build_analysis_snapshot(
            portfolio,
            base_currency="EUR",
            provider_symbols={("AAA", "NASDAQ"): "AAA"},
            price_provider=price_provider,
            fx_provider=fx_provider,
        )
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

        self.assertEqual(valuation.total_market_value_base, Decimal("22.08"))
        self.assertEqual(risk.observations, 2)

    def test_records_expected_data_unavailability_without_fabricating_values(self) -> None:
        portfolio = _portfolio(
            "AAA,NASDAQ,1,10,USD\n"
            "BBB,NYSE,1,10,EUR\n"
        )
        price_provider = FakePriceProvider(
            {"BBB": _price_history("BBB", (10, 11, 12))},
            failures={"AAA": MarketDataUnavailable("no price history")},
        )
        fx_provider = FakeFXProvider(
            {},
            failures={("USD", "EUR"): MarketDataUnavailable("no FX history")},
        )

        snapshot = build_analysis_snapshot(
            portfolio,
            base_currency="EUR",
            provider_symbols={
                ("AAA", "NASDAQ"): "AAA",
                ("BBB", "NYSE"): "BBB",
            },
            price_provider=price_provider,
            fx_provider=fx_provider,
        )

        self.assertEqual(len(snapshot.issues), 2)
        self.assertEqual(
            {issue.data_kind for issue in snapshot.issues},
            {"price_history", "fx_history"},
        )
        self.assertNotIn(("AAA", "NASDAQ"), snapshot.price_histories)
        self.assertEqual(snapshot.current_fx_rates_to_base, {"EUR": Decimal("1")})
        with self.assertRaisesRegex(ValueError, "Missing price history"):
            calculate_valuation(
                portfolio,
                snapshot.price_histories,
                snapshot.current_fx_rates_to_base,
                base_currency="EUR",
            )

    def test_requires_an_explicit_provider_symbol_for_each_holding(self) -> None:
        portfolio = _portfolio("AAA,NASDAQ,1,10,USD\n")

        with self.assertRaisesRegex(SnapshotInputError, "Missing provider symbols"):
            build_analysis_snapshot(
                portfolio,
                base_currency="EUR",
                provider_symbols={},
                price_provider=FakePriceProvider({}),
                fx_provider=FakeFXProvider({}),
            )


if __name__ == "__main__":
    unittest.main()
