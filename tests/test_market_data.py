import unittest
from datetime import date, datetime, timezone
from decimal import Decimal
from unittest.mock import Mock

import pandas as pd

from portfolio_analyzer.data.market_data import (
    FXRateBar,
    FXRateHistory,
    MarketDataError,
    MarketDataUnavailable,
    YahooFinanceProvider,
    current_fx_rates_to_base,
    dated_fx_rates_to_base,
)


class YahooFinanceProviderTests(unittest.TestCase):
    def test_normalizes_history_and_requests_unadjusted_prices(self) -> None:
        frame = pd.DataFrame(
            {
                "Close": [100.0, 110.0],
                "Adj Close": [98.0, 109.0],
            },
            index=pd.to_datetime(["2025-01-02", "2025-01-03"]),
        )
        ticker = Mock()
        ticker.history.return_value = frame
        ticker_factory = Mock(return_value=ticker)

        result = YahooFinanceProvider(ticker_factory).get_price_history(
            "GOOGL", period="6mo"
        )

        ticker_factory.assert_called_once_with("GOOGL")
        ticker.history.assert_called_once_with(
            period="6mo",
            interval="1d",
            auto_adjust=False,
        )
        self.assertEqual(result.symbol, "GOOGL")
        self.assertEqual(result.source, "Yahoo Finance")
        self.assertEqual(result.bars[0].date, date(2025, 1, 2))
        self.assertEqual(result.bars[0].close, 100.0)
        self.assertEqual(result.bars[0].adjusted_close, 98.0)
        self.assertEqual(result.latest.close, 110.0)
        self.assertEqual(result.fetched_at.tzinfo, timezone.utc)
        self.assertEqual(result.warnings, ())

    def test_reports_missing_price_rows_and_missing_adjusted_prices(self) -> None:
        frame = pd.DataFrame(
            {
                "Close": [100.0, float("nan")],
                "Adj Close": [float("nan"), 99.0],
            },
            index=pd.to_datetime(["2025-01-02", "2025-01-03"]),
        )
        ticker = Mock()
        ticker.history.return_value = frame

        result = YahooFinanceProvider(lambda _: ticker, sleep=lambda _s: None).get_price_history("AAA")

        self.assertEqual(len(result.bars), 1)
        self.assertEqual(result.bars[0].adjusted_close, None)
        self.assertEqual(
            result.warnings,
            (
                "Skipped 1 row(s) without a closing price.",
                "Adjusted closing prices are missing for 1 row(s).",
            ),
        )

    def test_raises_when_provider_returns_no_rows(self) -> None:
        ticker = Mock()
        ticker.history.return_value = pd.DataFrame()

        with self.assertRaises(MarketDataUnavailable):
            YahooFinanceProvider(lambda _: ticker, sleep=lambda _s: None).get_price_history("UNKNOWN")

    def test_raises_when_close_column_is_missing(self) -> None:
        ticker = Mock()
        ticker.history.return_value = pd.DataFrame(
            {"Open": [10.0]},
            index=pd.to_datetime(["2025-01-02"]),
        )

        with self.assertRaises(MarketDataError) as error:
            YahooFinanceProvider(lambda _: ticker, sleep=lambda _s: None).get_price_history("AAA")

        self.assertIn("no Close column", str(error.exception))

    def test_rejects_non_numeric_or_invalid_closing_prices(self) -> None:
        for invalid_close in ("not-a-price", 0.0, float("inf")):
            with self.subTest(invalid_close=invalid_close):
                ticker = Mock()
                ticker.history.return_value = pd.DataFrame(
                    {"Close": [invalid_close]},
                    index=pd.to_datetime(["2025-01-02"]),
                )

                with self.assertRaises(MarketDataError):
                    YahooFinanceProvider(lambda _: ticker, sleep=lambda _s: None).get_price_history("AAA")

    def test_requires_a_non_empty_provider_symbol(self) -> None:
        with self.assertRaises(ValueError):
            YahooFinanceProvider(lambda _: Mock()).get_price_history(" ")

    def test_fetches_fx_pair_in_explicit_source_to_target_direction(self) -> None:
        frame = pd.DataFrame(
            {"Close": [0.91, 0.90]},
            index=pd.to_datetime(["2025-01-03", "2025-01-02"]),
        )
        ticker = Mock()
        ticker.history.return_value = frame
        ticker_factory = Mock(return_value=ticker)

        result = YahooFinanceProvider(ticker_factory).get_fx_rate_history(
            "usd", "eur"
        )

        ticker_factory.assert_called_once_with("USDEUR=X")
        ticker.history.assert_called_once_with(
            period="1y",
            interval="1d",
            auto_adjust=False,
        )
        self.assertEqual(result.source_currency, "USD")
        self.assertEqual(result.target_currency, "EUR")
        self.assertEqual(result.bars[0].date, date(2025, 1, 2))
        self.assertEqual(result.latest.rate, 0.91)

    def test_builds_current_and_dated_fx_maps_for_analytics(self) -> None:
        history = FXRateHistory(
            source_currency="USD",
            target_currency="EUR",
            bars=(
                FXRateBar(date(2025, 1, 2), 0.90),
                FXRateBar(date(2025, 1, 3), 0.91),
            ),
            source="test",
            fetched_at=datetime(2025, 1, 4, tzinfo=timezone.utc),
        )

        current = current_fx_rates_to_base({"USD": history}, base_currency="EUR")
        dated = dated_fx_rates_to_base({"USD": history}, base_currency="EUR")

        self.assertEqual(current, {"EUR": Decimal("1"), "USD": Decimal("0.91")})
        self.assertEqual(
            dated,
            {
                "USD": {
                    date(2025, 1, 2): Decimal("0.9"),
                    date(2025, 1, 3): Decimal("0.91"),
                }
            },
        )

    def test_rejects_same_currency_or_wrong_pair_direction(self) -> None:
        provider = YahooFinanceProvider(lambda _: Mock())
        with self.assertRaisesRegex(ValueError, "must be different"):
            provider.get_fx_rate_history("EUR", "EUR")

        inverse_history = FXRateHistory(
            source_currency="EUR",
            target_currency="USD",
            bars=(),
            source="test",
            fetched_at=datetime(2025, 1, 4, tzinfo=timezone.utc),
        )
        with self.assertRaisesRegex(ValueError, "from USD to EUR"):
            current_fx_rates_to_base({"USD": inverse_history}, base_currency="EUR")


if __name__ == "__main__":
    unittest.main()
