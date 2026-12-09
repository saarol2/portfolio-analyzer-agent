import unittest
from datetime import timedelta

from portfolio_analyzer.data.service import AnalysisDataUnavailable
from portfolio_analyzer.data.market_data import MarketDataUnavailable

from fakes import CSV, NOW, make_data
from portfolio_analyzer.data.portfolio import parse_portfolio_csv
from portfolio_analyzer.data.symbols import resolve_yahoo_symbols
import io

PORTFOLIO = parse_portfolio_csv(io.StringIO(CSV))
SYMBOLS = resolve_yahoo_symbols(PORTFOLIO)


class Clock:
    def __init__(self) -> None:
        self.now = NOW

    def __call__(self):
        return self.now


class MarketDataServiceTests(unittest.TestCase):
    def test_second_request_is_served_from_cache_with_age(self) -> None:
        clock = Clock()
        service, prices, _, _ = make_data(clock=clock)

        first = service.get_snapshot("c1", PORTFOLIO, SYMBOLS, "EUR")
        calls_after_first = len(prices.calls)
        clock.now += timedelta(minutes=10)
        second = service.get_snapshot("c1", PORTFOLIO, SYMBOLS, "EUR")

        self.assertFalse(first.from_cache)
        self.assertTrue(second.from_cache)
        self.assertEqual(len(prices.calls), calls_after_first)
        self.assertEqual(second.metadata()["retrieval"], "cache")
        self.assertEqual(second.metadata()["age_minutes"], 10.0)

    def test_expired_entries_are_refetched(self) -> None:
        clock = Clock()
        service, prices, _, _ = make_data(clock=clock, ttl=timedelta(minutes=5))
        service.get_snapshot("c1", PORTFOLIO, SYMBOLS, "EUR")
        calls = len(prices.calls)
        clock.now += timedelta(minutes=6)

        again = service.get_snapshot("c1", PORTFOLIO, SYMBOLS, "EUR")

        self.assertFalse(again.from_cache)
        self.assertGreater(len(prices.calls), calls)

    def test_conversations_never_share_cached_data(self) -> None:
        service, prices, _, _ = make_data()
        service.get_snapshot("c1", PORTFOLIO, SYMBOLS, "EUR")
        calls = len(prices.calls)

        other = service.get_snapshot("c2", PORTFOLIO, SYMBOLS, "EUR")

        self.assertFalse(other.from_cache)
        self.assertGreater(len(prices.calls), calls)

    def test_invalidate_clears_only_that_conversation(self) -> None:
        service, _, fundamentals, _ = make_data()
        service.get_fundamentals("c1", "AAA")
        service.get_fundamentals("c2", "AAA")

        removed = service.invalidate("c1")

        self.assertEqual(removed, 1)
        self.assertFalse(service.get_fundamentals("c1", "AAA").from_cache)
        self.assertTrue(service.get_fundamentals("c2", "AAA").from_cache)

    def test_missing_price_data_raises_and_is_not_cached(self) -> None:
        service, prices, _, _ = make_data()
        original = prices.get_price_history

        def failing(symbol, **kwargs):
            if symbol == "AAA":
                raise MarketDataUnavailable("no data")
            return original(symbol, **kwargs)

        prices.get_price_history = failing
        with self.assertRaises(AnalysisDataUnavailable):
            service.get_snapshot("c1", PORTFOLIO, SYMBOLS, "EUR")
        prices.get_price_history = original
        self.assertFalse(service.get_snapshot("c1", PORTFOLIO, SYMBOLS, "EUR").from_cache)


if __name__ == "__main__":
    unittest.main()
