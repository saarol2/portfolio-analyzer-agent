import unittest
from datetime import datetime, timezone
from unittest.mock import Mock

import yfinance

from portfolio_analyzer.data.news import (
    NewsUnavailable,
    YahooFinanceNewsProvider,
)


class YahooFinanceNewsProviderTests(unittest.TestCase):
    as_of = datetime(2025, 1, 6, tzinfo=timezone.utc)

    def test_normalizes_yahoo_news_article_and_provider_metadata(self) -> None:
        ticker = Mock()
        ticker.news = [
            {
                "id": "article-1",
                "content": {
                    "title": "Example company announces results",
                    "summary": "The company reported quarterly results.",
                    "pubDate": "2025-01-05T12:30:00Z",
                    "provider": {"displayName": "Example News"},
                    "canonicalUrl": {"url": "https://example.test/article-1"},
                    "finance": {
                        "stockTickers": [{"symbol": "EXM"}, {"symbol": "PEER"}]
                    },
                },
            }
        ]
        ticker_factory = Mock(return_value=ticker)

        result = YahooFinanceNewsProvider(
            ticker_factory,
            clock=lambda: self.as_of,
        ).get_company_news(" EXM ")

        ticker_factory.assert_called_once_with("EXM")
        self.assertEqual(result.provider_symbol, "EXM")
        self.assertEqual(result.source, "Yahoo Finance via yfinance")
        self.assertEqual(len(result.articles), 1)
        article = result.articles[0]
        self.assertEqual(article.article_id, "EXM:article-1")
        self.assertEqual(article.title, "Example company announces results")
        self.assertEqual(article.summary, "The company reported quarterly results.")
        self.assertEqual(article.publisher, "Example News")
        self.assertEqual(
            article.published_at,
            datetime(2025, 1, 5, 12, 30, tzinfo=timezone.utc),
        )
        self.assertEqual(article.url, "https://example.test/article-1")
        self.assertEqual(article.related_symbols, ("EXM", "PEER"))

    def test_supports_legacy_yfinance_news_shape(self) -> None:
        ticker = Mock()
        ticker.news = [
            {
                "uuid": "legacy-article",
                "title": "Example company update",
                "publisher": "Example Wire",
                "link": "https://example.test/legacy",
                "providerPublishTime": 1736078400,
                "relatedTickers": ["EXM"],
            }
        ]

        result = YahooFinanceNewsProvider(
            lambda _: ticker,
            clock=lambda: self.as_of,
        ).get_company_news("EXM")

        article = result.articles[0]
        self.assertEqual(article.article_id, "EXM:legacy-article")
        self.assertEqual(article.publisher, "Example Wire")
        self.assertEqual(article.url, "https://example.test/legacy")
        self.assertEqual(
            article.published_at,
            datetime(2025, 1, 5, 12, 0, tzinfo=timezone.utc),
        )
        self.assertEqual(article.related_symbols, ("EXM",))

    def test_skips_malformed_items_and_warns_when_metadata_is_missing(self) -> None:
        ticker = Mock()
        ticker.news = [
            {"content": {"summary": "No title"}},
            {
                "content": {
                    "title": "A story without a source URL",
                    "pubDate": "2025-01-05T12:30:00Z",
                }
            },
            {"content": {"title": "An undated story"}},
        ]

        result = YahooFinanceNewsProvider(
            lambda _: ticker,
            clock=lambda: self.as_of,
        ).get_company_news("EXM")

        self.assertEqual(len(result.articles), 1)
        self.assertEqual(
            result.articles[0].published_at,
            datetime(2025, 1, 5, 12, 30, tzinfo=timezone.utc),
        )
        self.assertIsNone(result.articles[0].url)
        self.assertTrue(any("without a title" in warning for warning in result.warnings))
        self.assertTrue(any("publication date" in warning for warning in result.warnings))
        self.assertTrue(any("source URL" in warning for warning in result.warnings))

    def test_empty_news_returns_empty_result_and_yahoo_errors_raise(self) -> None:
        empty_ticker = Mock()
        empty_ticker.news = []
        result = YahooFinanceNewsProvider(
            lambda _: empty_ticker,
            clock=lambda: self.as_of,
        ).get_company_news("EXM")
        self.assertEqual(result.provider_symbol, "EXM")
        self.assertEqual(result.articles, ())
        self.assertTrue(any("within the last 30 days" in w for w in result.warnings))

        class FailingTicker:
            @property
            def news(self):
                raise yfinance.exceptions.YFException("Yahoo unavailable")

        with self.assertRaisesRegex(NewsUnavailable, "Yahoo unavailable"):
            YahooFinanceNewsProvider(
                lambda _: FailingTicker(),
                clock=lambda: self.as_of,
            ).get_company_news("EXM")

    def test_requires_positive_article_limit(self) -> None:
        with self.assertRaises(ValueError):
            YahooFinanceNewsProvider(article_limit=0)

    def test_includes_only_articles_within_the_30_day_window(self) -> None:
        ticker = Mock()
        ticker.news = [
            {
                "id": "recent",
                "content": {
                    "title": "Recent report",
                    "pubDate": "2025-01-05T12:00:00Z",
                },
            },
            {
                "id": "boundary",
                "content": {
                    "title": "Boundary report",
                    "pubDate": "2024-12-07T00:00:00Z",
                },
            },
            {
                "id": "stale",
                "content": {
                    "title": "Stale report",
                    "pubDate": "2024-12-06T12:00:00Z",
                },
            },
            {"id": "undated", "content": {"title": "Undated report"}},
            {
                "id": "future",
                "content": {
                    "title": "Future report",
                    "pubDate": "2025-01-06T12:00:00Z",
                },
            },
        ]

        result = YahooFinanceNewsProvider(
            lambda _: ticker,
            clock=lambda: self.as_of,
        ).get_company_news("EXM")

        self.assertEqual(
            [article.article_id for article in result.articles],
            ["EXM:recent", "EXM:boundary"],
        )
        self.assertEqual(result.freshness_window_days, 30)
        self.assertTrue(any("older than 30 days" in warning for warning in result.warnings))
        self.assertTrue(any("future-dated" in warning for warning in result.warnings))
        self.assertTrue(
            any("without a usable publication date" in warning
                for warning in result.warnings)
        )

    def test_reports_when_all_returned_news_is_older_than_the_window(self) -> None:
        ticker = Mock()
        ticker.news = [
            {
                "id": "stale-1",
                "content": {
                    "title": "Older report",
                    "pubDate": "2024-12-05T12:00:00Z",
                },
            },
            {
                "id": "stale-2",
                "content": {
                    "title": "Another older report",
                    "pubDate": "2024-11-05T12:00:00Z",
                },
            },
        ]

        result = YahooFinanceNewsProvider(
            lambda _: ticker,
            clock=lambda: self.as_of,
        ).get_company_news("EXM")
        self.assertEqual(result.articles, ())
        self.assertTrue(
            any("within the last 30 days" in w and "2 article(s) were older" in w for w in result.warnings)
        )

    def test_requires_positive_freshness_window(self) -> None:
        with self.assertRaises(ValueError):
            YahooFinanceNewsProvider(max_age_days=0)


if __name__ == "__main__":
    unittest.main()
