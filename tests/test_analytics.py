import io
import unittest
from datetime import date, datetime, timezone
from decimal import Decimal

from portfolio_analyzer.analytics.metrics import (
    PortfolioAnalyticsError,
    calculate_risk,
    calculate_valuation,
)
from portfolio_analyzer.data.market_data import PriceBar, PriceHistory
from portfolio_analyzer.data.portfolio import parse_portfolio_csv


def _history(
    symbol: str,
    values: tuple[tuple[str, float, float | None], ...],
) -> PriceHistory:
    return PriceHistory(
        symbol=symbol,
        bars=tuple(
            PriceBar(
                date=date.fromisoformat(day),
                close=close,
                adjusted_close=adjusted_close,
            )
            for day, close, adjusted_close in values
        ),
        source="test",
        fetched_at=datetime(2025, 1, 4, tzinfo=timezone.utc),
    )


class PortfolioValuationTests(unittest.TestCase):
    def test_calculates_local_values_base_allocation_and_concentration(self) -> None:
        portfolio = parse_portfolio_csv(
            _csv(
                "AAA,NASDAQ,2,8,USD\n"
                "BBB,LSE,1,3,GBP\n"
            )
        )
        histories = {
            ("AAA", "NASDAQ"): _history("AAA", (("2025-01-03", 10, 9.8),)),
            ("BBB", "LSE"): _history("BBB", (("2025-01-03", 20, 19.5),)),
        }

        result = calculate_valuation(
            portfolio,
            histories,
            {"EUR": Decimal("1"), "USD": Decimal("0.9"), "GBP": Decimal("1.2")},
            base_currency="EUR",
        )

        first, second = result.holdings
        self.assertEqual(result.total_market_value_base, Decimal("42.0"))
        self.assertEqual(first.market_value_local, Decimal("20"))
        self.assertEqual(first.unrealized_gain_local, Decimal("4"))
        self.assertEqual(first.unrealized_gain_percent, Decimal("25"))
        self.assertEqual(first.market_value_base, Decimal("18.0"))
        self.assertEqual(second.market_value_base, Decimal("24.0"))
        self.assertAlmostEqual(float(first.allocation_percent), 18 / 42 * 100)
        self.assertAlmostEqual(float(result.concentration_hhi), 25 / 49)
        self.assertEqual(
            tuple(item.currency for item in result.currency_allocations),
            ("GBP", "USD"),
        )

    def test_requires_history_and_base_currency_rate(self) -> None:
        portfolio = parse_portfolio_csv(_csv("AAA,NASDAQ,1,10,USD\n"))
        histories = {
            ("AAA", "NASDAQ"): _history("AAA", (("2025-01-03", 11, 10.5),))
        }

        with self.assertRaisesRegex(PortfolioAnalyticsError, "Missing price history"):
            calculate_valuation(
                portfolio,
                {},
                {"EUR": 1, "USD": 0.9},
                base_currency="EUR",
            )
        with self.assertRaisesRegex(PortfolioAnalyticsError, "EUR=1"):
            calculate_valuation(
                portfolio,
                histories,
                {"USD": 0.9},
                base_currency="EUR",
            )
        with self.assertRaisesRegex(PortfolioAnalyticsError, "Missing FX rate"):
            calculate_valuation(
                portfolio,
                histories,
                {"EUR": 1},
                base_currency="EUR",
            )


class PortfolioRiskTests(unittest.TestCase):
    def test_includes_historical_fx_changes_in_foreign_holding_risk(self) -> None:
        portfolio = parse_portfolio_csv(_csv("AAA,NASDAQ,1,100,USD\n"))
        days = (date(2025, 1, 2), date(2025, 1, 3), date(2025, 1, 4))
        histories = {
            ("AAA", "NASDAQ"): _history(
                "AAA",
                tuple(
                    (day.isoformat(), 100.0, 100.0)
                    for day in days
                ),
            )
        }
        valuation = calculate_valuation(
            portfolio,
            histories,
            {"EUR": 1, "USD": 1},
            base_currency="EUR",
        )

        result = calculate_risk(
            portfolio,
            valuation,
            histories,
            {"USD": dict(zip(days, (1.0, 1.1, 1.0)))},
        )

        self.assertAlmostEqual(
            result.holdings[0].maximum_drawdown_percent or 0,
            (1 / 1.1 - 1) * 100,
            places=8,
        )

    def test_calculates_weighted_risk_and_pairwise_correlation(self) -> None:
        portfolio = parse_portfolio_csv(
            _csv(
                "AAA,NYSE,1,100,EUR\n"
                "BBB,NASDAQ,1,100,EUR\n"
            )
        )
        days = ("2025-01-02", "2025-01-03", "2025-01-04")
        histories = {
            ("AAA", "NYSE"): _history(
                "AAA",
                tuple(zip(days, (100.0, 110.0, 99.0), (100.0, 110.0, 99.0))),
            ),
            ("BBB", "NASDAQ"): _history(
                "BBB",
                tuple(zip(days, (100.0, 90.0, 99.0), (100.0, 90.0, 99.0))),
            ),
        }
        valuation = calculate_valuation(
            portfolio,
            histories,
            {"EUR": 1},
            base_currency="EUR",
        )

        result = calculate_risk(portfolio, valuation, histories, {})

        self.assertEqual(result.observations, 2)
        self.assertAlmostEqual(result.annualized_volatility_percent or 0, 0, places=8)
        self.assertAlmostEqual(result.maximum_drawdown_percent or 0, 0, places=8)
        self.assertEqual(len(result.holdings), 2)
        self.assertAlmostEqual(
            result.holdings[0].maximum_drawdown_percent or 0, -10, places=8
        )
        self.assertEqual(len(result.correlations), 1)
        self.assertAlmostEqual(result.correlations[0].correlation or 0, -1, places=8)

    def test_reports_the_historical_period_each_metric_was_calculated_from(self) -> None:
        portfolio = parse_portfolio_csv(
            _csv("AAA,NYSE,1,100,EUR\nBBB,NASDAQ,1,100,EUR\n")
        )
        long_days = ("2025-01-02", "2025-01-03", "2025-01-04", "2025-01-05")
        short_days = long_days[1:]  # BBB history starts one day later
        histories = {
            ("AAA", "NYSE"): _history("AAA", tuple(zip(long_days, (100, 101, 103, 102), (100, 101, 103, 102)))),
            ("BBB", "NASDAQ"): _history("BBB", tuple(zip(short_days, (50, 52, 51), (50, 52, 51)))),
        }
        valuation = calculate_valuation(portfolio, histories, {"EUR": 1}, base_currency="EUR")

        result = calculate_risk(portfolio, valuation, histories, {})

        aaa, bbb = result.holdings
        self.assertEqual((aaa.start_date, aaa.end_date), (date(2025, 1, 2), date(2025, 1, 5)))
        self.assertEqual((bbb.start_date, bbb.end_date), (date(2025, 1, 3), date(2025, 1, 5)))
        # Portfolio and correlation use only the dates every series shares.
        self.assertEqual((result.start_date, result.end_date), (date(2025, 1, 3), date(2025, 1, 5)))
        pair = result.correlations[0]
        self.assertEqual((pair.start_date, pair.end_date), (date(2025, 1, 3), date(2025, 1, 5)))
        self.assertEqual(result.observations, 2)

    def test_requires_adjusted_prices_and_dated_foreign_exchange_rates(self) -> None:
        portfolio = parse_portfolio_csv(_csv("AAA,LSE,1,10,GBP\n"))
        histories = {
            ("AAA", "LSE"): _history("AAA", (("2025-01-03", 11, 10.5),))
        }
        valuation = calculate_valuation(
            portfolio,
            histories,
            {"EUR": 1, "GBP": 1.1},
            base_currency="EUR",
        )

        with self.assertRaisesRegex(PortfolioAnalyticsError, "Missing dated FX rate"):
            calculate_risk(portfolio, valuation, histories, {})

        no_adjusted_history = {
            ("AAA", "LSE"): _history("AAA", (("2025-01-03", 11, None),))
        }
        with self.assertRaisesRegex(PortfolioAnalyticsError, "Missing adjusted close"):
            calculate_risk(
                portfolio,
                valuation,
                no_adjusted_history,
                {"GBP": {date(2025, 1, 3): 1.1}},
            )

    def test_skips_boundary_dates_without_matching_fx_rate_and_warns(self) -> None:
        """Stock 1y history can start 1 trading day earlier than 24h FX 1y history on Mondays."""
        portfolio = parse_portfolio_csv(_csv("NVDA,NASDAQ,2,100,USD\nSAP,XETRA,1,200,EUR\n"))
        histories = {
            ("NVDA", "NASDAQ"): _history(
                "NVDA",
                (
                    ("2025-12-12", 100, 100),  # Friday before FX 1y window starts
                    ("2025-12-15", 102, 102),
                    ("2025-12-16", 105, 105),
                    ("2025-12-17", 103, 103),
                ),
            ),
            ("SAP", "XETRA"): _history(
                "SAP.DE",
                (
                    ("2025-12-15", 200, 200),
                    ("2025-12-16", 204, 204),
                    ("2025-12-17", 202, 202),
                ),
            ),
        }
        fx_by_date = {
            "USD": {
                date(2025, 12, 15): 0.90,
                date(2025, 12, 16): 0.91,
                date(2025, 12, 17): 0.90,
            }
        }
        valuation = calculate_valuation(
            portfolio, histories, {"EUR": 1, "USD": 0.90}, base_currency="EUR"
        )

        result = calculate_risk(portfolio, valuation, histories, fx_by_date)

        self.assertIsNotNone(result.annualized_volatility_percent)
        self.assertIsNotNone(result.maximum_drawdown_percent)
        self.assertEqual((result.start_date, result.end_date), (date(2025, 12, 15), date(2025, 12, 17)))
        self.assertEqual(result.observations, 2)
        self.assertTrue(any("2025-12-12" in w and "NVDA" in w for w in result.warnings))

        # Still fails explicitly if ZERO dates overlap with FX rates.
        disjoint_fx = {"USD": {date(2026, 1, 5): 0.90}}
        with self.assertRaisesRegex(PortfolioAnalyticsError, "Missing dated FX rate for USD on 2025-12-12"):
            calculate_risk(portfolio, valuation, histories, disjoint_fx)


def _csv(holdings: str) -> io.StringIO:
    return io.StringIO(
        "Symbol,Exchange,Quantity,AverageCostPerShare,Currency\n" f"{holdings}"
    )


if __name__ == "__main__":
    unittest.main()
