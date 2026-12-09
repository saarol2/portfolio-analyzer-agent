import unittest
from datetime import date, datetime, timezone
from decimal import Decimal
from unittest.mock import Mock

from portfolio_analyzer.data.fundamentals import (
    FundamentalsUnavailable,
    YahooFinanceFundamentalsProvider,
)


class YahooFinanceFundamentalsProviderTests(unittest.TestCase):
    def test_normalizes_profile_metrics_currency_and_reporting_period(self) -> None:
        ticker = Mock()
        ticker.get_info.return_value = {
            "shortName": "Example Corp",
            "sector": "Technology",
            "industry": "Software",
            "longBusinessSummary": "Example business description.",
            "currency": "GBP",
            "financialCurrency": "USD",
            "mostRecentQuarter": int(
                datetime(2025, 3, 31, tzinfo=timezone.utc).timestamp()
            ),
            "marketCap": 1_000_000_000,
            "totalRevenue": 2_500_000_000,
            "operatingIncome": 500_000_000,
            "netIncomeToCommon": 350_000_000,
            "trailingEps": 3.5,
            "forwardEps": 4.0,
            "trailingPE": 22.0,
            "forwardPE": 19.0,
            "totalCash": 200_000_000,
            "totalDebt": 100_000_000,
            "freeCashflow": 300_000_000,
            "dividendYield": 0.012,
        }
        ticker_factory = Mock(return_value=ticker)

        result = YahooFinanceFundamentalsProvider(ticker_factory).get_company_fundamentals(
            " EXM "
        )

        ticker_factory.assert_called_once_with("EXM")
        self.assertEqual(result.company_name, "Example Corp")
        self.assertEqual(result.sector, "Technology")
        self.assertEqual(result.business_summary, "Example business description.")
        self.assertEqual(result.quote_currency, "GBP")
        self.assertEqual(result.financial_currency, "USD")
        self.assertEqual(result.metrics["market_cap"].currency, "GBP")
        self.assertEqual(
            result.metrics["revenue_ttm"].value,
            Decimal("2500000000"),
        )
        self.assertEqual(result.metrics["revenue_ttm"].currency, "USD")
        self.assertEqual(
            result.metrics["revenue_ttm"].period,
            "trailing_12_months",
        )
        self.assertEqual(
            result.metrics["revenue_ttm"].period_end,
            date(2025, 3, 31),
        )
        self.assertEqual(result.metrics["forward_pe"].period, "forward")
        self.assertIsNone(result.metrics["forward_pe"].currency)
        self.assertEqual(
            result.metrics["dividend_yield"].value,
            Decimal("0.012"),
        )
        self.assertEqual(result.warnings, ())

    def test_preserves_missing_and_invalid_fields_as_warnings(self) -> None:
        ticker = Mock()
        ticker.get_info.return_value = {
            "financialCurrency": "EUR",
            "totalRevenue": "not-a-number",
        }

        result = YahooFinanceFundamentalsProvider(
            lambda _: ticker
        ).get_company_fundamentals("MISSING")

        self.assertIsNone(result.metrics["revenue_ttm"].value)
        self.assertIsNone(result.metrics["market_cap"].value)
        self.assertTrue(
            any("non-numeric totalRevenue" in warning for warning in result.warnings)
        )
        self.assertTrue(
            any("did not provide marketCap" in warning for warning in result.warnings)
        )
        self.assertTrue(
            any("mostRecentQuarter" in warning for warning in result.warnings)
        )

    def test_bounds_company_summary_length(self) -> None:
        ticker = Mock()
        ticker.get_info.return_value = {
            "longBusinessSummary": "A" * 1500,
        }

        result = YahooFinanceFundamentalsProvider(
            lambda _: ticker
        ).get_company_fundamentals("EXM")

        self.assertEqual(len(result.business_summary or ""), 1200)
        self.assertTrue((result.business_summary or "").endswith("..."))

    def test_normalizes_yahoo_percent_dividend_yield_to_fraction(self) -> None:
        ticker = Mock()
        ticker.get_info.return_value = {
            "financialCurrency": "DKK",
            "dividendYield": 4.14,
        }

        result = YahooFinanceFundamentalsProvider(
            lambda _: ticker
        ).get_company_fundamentals("NOVO-B.CO")

        self.assertEqual(
            result.metrics["dividend_yield"].value,
            Decimal("0.0414"),
        )
        self.assertTrue(
            any("interpreted it as a percentage" in warning
                for warning in result.warnings)
        )

    def test_raises_when_provider_has_no_company_data(self) -> None:
        ticker = Mock()
        ticker.get_info.return_value = {}

        with self.assertRaises(FundamentalsUnavailable):
            YahooFinanceFundamentalsProvider(
                lambda _: ticker
            ).get_company_fundamentals("UNKNOWN")

    def test_requires_a_non_empty_provider_symbol(self) -> None:
        with self.assertRaises(ValueError):
            YahooFinanceFundamentalsProvider(
                lambda _: Mock()
            ).get_company_fundamentals(" ")


if __name__ == "__main__":
    unittest.main()
