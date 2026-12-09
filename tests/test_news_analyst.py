import unittest
from datetime import datetime, timezone
from unittest.mock import patch

from portfolio_analyzer.news import CompanyNews, NewsArticle
from portfolio_analyzer.news_analyst import (
    NewsAnalysisDraft,
    NewsAnalysisValidationError,
    NewsFindingDraft,
    create_news_analyst_agent,
    enrich_news_analysis,
    serialize_news_batch,
)


class NewsAnalystTests(unittest.TestCase):
    def setUp(self) -> None:
        self.article = NewsArticle(
            article_id="EXM:article-1",
            provider_symbol="EXM",
            title="Example company announces results",
            summary="The company reported quarterly results.",
            publisher="Example News",
            published_at=datetime(2025, 1, 5, 12, 30, tzinfo=timezone.utc),
            url="https://example.test/article-1",
            related_symbols=("EXM",),
        )
        self.company_news = CompanyNews(
            provider_symbol="EXM",
            articles=(self.article,),
            source="test provider",
            fetched_at=datetime(2025, 1, 5, 12, 31, tzinfo=timezone.utc),
            freshness_window_days=30,
        )

    def test_serializes_article_evidence_with_dates_and_references(self) -> None:
        payload = serialize_news_batch((self.company_news,))

        company = payload["companies"][0]
        self.assertEqual(company["provider_symbol"], "EXM")
        self.assertEqual(company["freshness_window_days"], 30)
        self.assertEqual(
            company["articles"][0]["published_at"],
            "2025-01-05T12:30:00+00:00",
        )
        self.assertEqual(
            company["articles"][0]["url"],
            "https://example.test/article-1",
        )

    def test_enrichment_attaches_exact_source_and_publication_metadata(self) -> None:
        draft = NewsAnalysisDraft(
            summary="One relevant company update was identified.",
            findings=[
                NewsFindingDraft(
                    provider_symbol="EXM",
                    article_id="EXM:article-1",
                    evidence_status="reported",
                    impact_category="neutral",
                    summary="The article reports quarterly results.",
                    potential_implication="Results may affect company performance.",
                )
            ],
            limitations="The analysis is limited to the retrieved article.",
        )

        result = enrich_news_analysis(draft, (self.company_news,))

        company = result.companies[0]
        self.assertEqual(company.source, "test provider")
        self.assertEqual(company.freshness_window_days, 30)
        self.assertEqual(company.available_article_count, 1)
        finding = company.findings[0]
        self.assertEqual(finding.title, self.article.title)
        self.assertEqual(finding.publisher, "Example News")
        self.assertEqual(
            finding.published_at,
            "2025-01-05T12:30:00+00:00",
        )
        self.assertEqual(finding.url, self.article.url)
        self.assertEqual(finding.evidence_status, "reported")

    def test_rejects_an_article_reference_not_in_the_retrieved_batch(self) -> None:
        draft = NewsAnalysisDraft(
            summary="A news item was found.",
            findings=[
                NewsFindingDraft(
                    provider_symbol="EXM",
                    article_id="EXM:invented",
                    evidence_status="unclear",
                    impact_category="neutral",
                    summary="Unsupported article.",
                    potential_implication="Unknown.",
                )
            ],
            limitations="The dataset is limited.",
        )

        with self.assertRaisesRegex(NewsAnalysisValidationError, "unavailable article"):
            enrich_news_analysis(draft, (self.company_news,))

    def test_creates_batched_tool_agent_with_source_grounding_instructions(self) -> None:
        with patch(
            "portfolio_analyzer.news_analyst.create_lehmus_model",
            return_value="openai/test-model",
        ):
            agent = create_news_analyst_agent((self.company_news,))

        self.assertEqual(agent.name, "news_analyst")
        self.assertEqual(len(agent.tools), 1)
        self.assertIsNone(agent.output_schema)
        self.assertIn("exactly once", agent.instruction)
        self.assertIn("Do not skip the tool call", agent.instruction)
        self.assertIn("do not invent facts", agent.instruction)
        self.assertIn("speculative", agent.instruction)


if __name__ == "__main__":
    unittest.main()
