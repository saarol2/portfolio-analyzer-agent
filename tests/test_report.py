import unittest
from contextlib import redirect_stdout
from datetime import datetime, timezone
from decimal import Decimal
from io import StringIO
from types import MappingProxyType, SimpleNamespace
from typing import cast
from unittest.mock import Mock, patch

from portfolio_analyzer import cli
from portfolio_analyzer.analysis_service import AnalysisResult
from portfolio_analyzer.analytics import (
    CurrencyAllocation,
    HoldingCorrelation,
    HoldingRisk,
    HoldingValuation,
    PortfolioRisk,
    PortfolioValuation,
)
from portfolio_analyzer.financial_analyst import (
    CompanyFinancialAnalysis,
    FinancialAnalysis,
    FinancialFinding,
    FinancialPeerComparison,
    FinancialPeerSelection,
)
from portfolio_analyzer.fundamentals import CompanyFundamentals
from portfolio_analyzer.peer_discovery import PeerSuggestionDraft
from portfolio_analyzer.news_analyst import (
    CompanyNewsAnalysis,
    NewsAnalysis,
    NewsFinding,
)
from portfolio_analyzer.portfolio import Portfolio, PortfolioHolding
from portfolio_analyzer.report import render_portfolio_report
from portfolio_analyzer.risk_analyst import RiskAnalysis, RiskFinding
from portfolio_analyzer.snapshot import RetrievalIssue


def _company_profile(
    provider_symbol: str,
    company_name: str,
) -> CompanyFundamentals:
    return CompanyFundamentals(
        provider_symbol=provider_symbol,
        company_name=company_name,
        sector=None,
        industry=None,
        quote_currency=None,
        financial_currency=None,
        metrics=MappingProxyType({}),
        source="Example data source",
        fetched_at=datetime(2026, 12, 8, tzinfo=timezone.utc),
    )


class PortfolioReportTests(unittest.TestCase):
    def setUp(self) -> None:
        valuation = PortfolioValuation(
            base_currency="EUR",
            holdings=(
                HoldingValuation(
                    symbol="AAA",
                    exchange="NYSE",
                    currency="USD",
                    quantity=Decimal("10"),
                    latest_close_local=Decimal("100"),
                    market_value_local=Decimal("1000"),
                    cost_basis_local=Decimal("900"),
                    unrealized_gain_local=Decimal("100"),
                    unrealized_gain_percent=Decimal("11.11"),
                    market_value_base=Decimal("1000"),
                    allocation_percent=Decimal("100"),
                ),
            ),
            total_market_value_base=Decimal("1000"),
            currency_allocations=(
                CurrencyAllocation(
                    currency="USD",
                    market_value_base=Decimal("1000"),
                    allocation_percent=Decimal("100"),
                ),
            ),
            concentration_hhi=Decimal("1"),
        )
        risk = PortfolioRisk(
            base_currency="EUR",
            methodology="Current weights applied to historical returns.",
            observations=20,
            annualized_volatility_percent=18.5,
            maximum_drawdown_percent=-12.0,
            holdings=(
                HoldingRisk(
                    symbol="AAA",
                    exchange="NYSE",
                    observations=20,
                    annualized_volatility_percent=20.0,
                    maximum_drawdown_percent=-14.0,
                ),
            ),
            correlations=(
                HoldingCorrelation(
                    first_symbol="AAA",
                    second_symbol="BBB",
                    observations=19,
                    correlation=0.75,
                ),
            ),
            warnings=("Limited market history.",),
        )
        snapshot = SimpleNamespace(
            created_at=datetime(2026, 12, 8, tzinfo=timezone.utc),
            fundamentals={
                ("AAA", "NYSE"): SimpleNamespace(
                    provider_symbol="AAA",
                    company_name="Example Corp",
                    sector="Technology",
                )
            },
            provider_symbols={("AAA", "NYSE"): "AAA"},
            news={
                ("AAA", "NYSE"): SimpleNamespace(provider_symbol="AAA")
            },
            warnings=("AAA: provider supplied limited metric data.",),
            issues=(
                RetrievalIssue(
                    data_kind="news",
                    identifier="BBB (BBB)",
                    message="No fresh articles were returned.",
                ),
            ),
        )
        self.result = cast(
            AnalysisResult,
            SimpleNamespace(
                snapshot=snapshot,
                valuation=valuation,
                risk=risk,
            ),
        )

        self.financial_analysis = FinancialAnalysis(
            summary="Financial summary.",
            companies=[
                CompanyFinancialAnalysis(
                    provider_symbol="AAA",
                    company_name="Example Corp",
                    sector="Technology",
                    industry="Software",
                    quote_currency="USD",
                    financial_currency="USD",
                    source="Example data source",
                    available_metric_count=1,
                    findings=[
                        FinancialFinding(
                            metric="forward_eps",
                            value="2.5",
                            unit="currency_per_share",
                            currency="USD",
                            period="forward",
                            period_end=None,
                            source_field="forwardEps",
                            interpretation="This is an estimate.",
                        )
                    ],
                    warnings=[],
                )
            ],
            peer_selections=[
                FinancialPeerSelection(
                    subject_provider_symbol="AAA",
                    peer_provider_symbol="BBB",
                    subject_company_name="Example Corp",
                    peer_company_name="Peer Corp",
                    peer_sector="Technology",
                    peer_industry="Software",
                    discovery_rationale="Both sell business software.",
                    rationale="The retrieved profiles show overlapping products.",
                )
            ],
            peer_comparisons=[
                FinancialPeerComparison(
                    subject_provider_symbol="AAA",
                    peer_provider_symbol="BBB",
                    subject_company_name="Example Corp",
                    peer_company_name="Peer Corp",
                    metric="revenue_ttm",
                    subject_value="2500000000",
                    peer_value="2000000000",
                    unit="currency",
                    currency="USD",
                    period="trailing_12_months",
                    subject_period_end="2025-03-31",
                    peer_period_end="2025-03-31",
                    subject_source="Example data source",
                    peer_source="Peer data source",
                    subject_source_field="totalRevenue",
                    peer_source_field="totalRevenue",
                    relative_position="subject_higher",
                    interpretation="The subject reports a higher trailing revenue.",
                )
            ],
            limitations="Financial data may be incomplete.",
        )
        self.news_analysis = NewsAnalysis(
            summary="News summary.",
            companies=[
                CompanyNewsAnalysis(
                    provider_symbol="AAA",
                    source="Example news source",
                    freshness_window_days=30,
                    available_article_count=1,
                    findings=[
                        NewsFinding(
                            provider_symbol="AAA",
                            article_id="AAA:article-1",
                            title="Example company announcement",
                            publisher="Example Publisher",
                            published_at="2026-12-08T10:00:00+00:00",
                            url="https://example.com/article",
                            evidence_status="reported",
                            impact_category="risk",
                            summary="The company announced a change.",
                            potential_implication="This may affect operations.",
                        )
                    ],
                    warnings=[],
                )
            ],
            limitations="News is based on article summaries.",
        )
        self.risk_analysis = RiskAnalysis(
            summary="Risk summary.",
            key_observations=[
                RiskFinding(
                    metric="portfolio_annualized_volatility_percent",
                    scope="portfolio",
                    value=18.5,
                    interpretation="This describes historical variation.",
                )
            ],
            limitations="Historical risk does not predict future risk.",
        )

    def test_combines_validated_analyses_and_deterministic_exposures(self) -> None:
        report = render_portfolio_report(
            self.result,
            financial_analysis=self.financial_analysis,
            news_analysis=self.news_analysis,
            risk_analysis=self.risk_analysis,
            peer_suggestions=(
                PeerSuggestionDraft(
                    subject_provider_symbol="AAA",
                    peer_provider_symbol="BBB",
                    suggested_company_name="Peer Corp",
                    rationale="Both sell business software.",
                ),
            ),
            analysis_errors=(),
            analysis_warnings=(),
        )

        self.assertIn("estimated portfolio value is 1,000.00 EUR", report)
        self.assertIn("| Technology | 100.00% |", report)
        self.assertIn("2.50 USD/share", report)
        self.assertIn("Example Corp vs Peer Corp - revenue_ttm", report)
        self.assertIn("Automatically Identified Potential Competitors", report)
        self.assertIn("Both sell business software.", report)
        self.assertIn("Selected by Financial Analyst.", report)
        self.assertIn("Profile assessment: The retrieved profiles show overlapping products.", report)
        self.assertIn("2,500,000,000.00 USD vs 2,000,000,000.00 USD", report)
        self.assertIn("Example company announcement", report)
        self.assertIn("https://example.com/article", report)
        self.assertIn("| AAA/BBB | 19 | 0.75 |", report)
        self.assertIn("This report is informational only", report)
        self.assertIn("No fresh articles were returned.", report)

    def test_reports_suggested_rejected_and_missing_candidates_per_holding(self) -> None:
        suggestions = (
            PeerSuggestionDraft(
                subject_provider_symbol="AAA",
                peer_provider_symbol="BBB",
                suggested_company_name="Peer Corp",
                rationale="Both sell business software.",
            ),
            PeerSuggestionDraft(
                subject_provider_symbol="AAA",
                peer_provider_symbol="CCC",
                suggested_company_name="Other Corp",
                rationale="Both provide enterprise platforms.",
            ),
        )
        report = render_portfolio_report(
            self.result,
            financial_analysis=self.financial_analysis,
            news_analysis=None,
            risk_analysis=None,
            peer_suggestions=suggestions,
            peer_fundamentals=(
                _company_profile("BBB", "Peer Corp"),
                _company_profile("CCC", "Other Corp"),
            ),
        )

        self.assertIn("#### Example Corp (AAA)", report)
        self.assertIn(
            "**Peer Corp (BBB)** - Selected by Financial Analyst.",
            report,
        )
        self.assertIn(
            "**Other Corp (CCC)** - Not selected by Financial Analyst; "
            "no rejection explanation was returned.",
            report,
        )

        no_candidate_report = render_portfolio_report(
            self.result,
            financial_analysis=self.financial_analysis.model_copy(
                update={"peer_selections": [], "peer_comparisons": []}
            ),
            news_analysis=None,
            risk_analysis=None,
        )
        self.assertIn(
            "Peer Discovery returned no candidates for this holding.",
            no_candidate_report,
        )

    def test_reports_candidates_as_pending_when_financial_analyst_fails(self) -> None:
        report = render_portfolio_report(
            self.result,
            financial_analysis=None,
            news_analysis=None,
            risk_analysis=None,
            peer_suggestions=(
                PeerSuggestionDraft(
                    subject_provider_symbol="AAA",
                    peer_provider_symbol="BBB",
                    suggested_company_name="Peer Corp",
                    rationale="Both sell business software.",
                ),
            ),
            peer_fundamentals=(
                _company_profile("BBB", "Peer Corp"),
            ),
            analysis_errors=("Financial Analyst failed: response invalid.",),
        )

        self.assertIn(
            "**Peer Corp (BBB)** - Pending review: the Financial Analyst "
            "did not complete.",
            report,
        )

    def test_reports_partial_results_and_agent_errors(self) -> None:
        report = render_portfolio_report(
            self.result,
            financial_analysis=None,
            news_analysis=None,
            risk_analysis=None,
            analysis_errors=("News Analyst failed: required tool call missing.",),
            analysis_warnings=(),
        )

        self.assertIn("This report is partial", report)
        self.assertIn("News Analyst failed: required tool call missing.", report)
        self.assertIn("## Portfolio Risk", report)
        self.assertIn("Risk Analyst Interpretation\n\nNot produced.", report)

    def test_distinguishes_financial_analyst_failure_from_missing_fundamentals(
        self,
    ) -> None:
        report = render_portfolio_report(
            self.result,
            financial_analysis=None,
            news_analysis=None,
            risk_analysis=None,
            analysis_errors=(
                "Financial Analyst failed: response validation failed.",
            ),
            analysis_warnings=(),
        )

        self.assertIn(
            "Not produced: the Financial Analyst failed; see Data Availability.",
            report,
        )
        self.assertNotIn(
            "Not produced: no company fundamentals were available.",
            report,
        )

    def test_cli_prints_a_single_report_and_returns_success(self) -> None:
        with (
            patch(
                "portfolio_analyzer.cli.load_portfolio_csv",
                return_value=Portfolio(
                    holdings=(
                        PortfolioHolding(
                            symbol="AAA",
                            exchange="NYSE",
                            quantity=Decimal("1"),
                            average_cost_per_share=Decimal("10"),
                            currency="USD",
                        ),
                    )
                ),
            ),
            patch("portfolio_analyzer.cli.YahooFinanceProvider"),
            patch("portfolio_analyzer.cli.YahooFinanceFundamentalsProvider"),
            patch("portfolio_analyzer.cli.YahooFinanceNewsProvider"),
            patch(
                "portfolio_analyzer.cli.analyze_portfolio",
                return_value=self.result,
            ) as analyze_mock,
            patch(
                "portfolio_analyzer.cli._run_peer_discovery_agent",
                new=Mock(),
            ),
            patch(
                "portfolio_analyzer.cli._run_financial_analyst",
                new=Mock(return_value=None),
            ),
            patch(
                "portfolio_analyzer.cli._run_news_analyst",
                new=Mock(return_value=None),
            ),
            patch(
                "portfolio_analyzer.cli._run_risk_analyst",
                new=Mock(return_value=None),
            ),
            patch(
                "portfolio_analyzer.cli.asyncio.run",
                side_effect=[
                    ((), ()),
                    self.financial_analysis,
                    self.news_analysis,
                    self.risk_analysis,
                ],
            ),
        ):
            output = StringIO()
            with redirect_stdout(output):
                status = cli.main(
                    ["portfolio.csv"]
                )

        self.assertEqual(status, 0)
        self.assertEqual(
            analyze_mock.call_args.kwargs["provider_symbols"],
            {("AAA", "NYSE"): "AAA"},
        )
        self.assertIn("# Portfolio Analysis Report", output.getvalue())
        self.assertIn("## Financial Analysis", output.getvalue())
        self.assertIn("## News Analysis", output.getvalue())
        self.assertIn("## Portfolio Risk", output.getvalue())

    def test_cli_fetches_ai_discovered_peers_without_a_peer_map(self) -> None:
        suggestion = PeerSuggestionDraft(
            subject_provider_symbol="AAA",
            peer_provider_symbol="BBB",
            suggested_company_name="Peer Corp",
            rationale="Both sell business software.",
        )
        fundamentals_provider = Mock()
        fundamentals_provider.get_company_fundamentals.return_value = (
            SimpleNamespace(
                provider_symbol="BBB",
                company_name="Peer Corp",
            )
        )
        financial_run = Mock(return_value=None)

        with (
            patch("portfolio_analyzer.cli.load_portfolio_csv"),
            patch("portfolio_analyzer.cli.resolve_yahoo_symbols", return_value={}),
            patch("portfolio_analyzer.cli.YahooFinanceProvider"),
            patch(
                "portfolio_analyzer.cli.YahooFinanceFundamentalsProvider",
                return_value=fundamentals_provider,
            ),
            patch("portfolio_analyzer.cli.YahooFinanceNewsProvider"),
            patch("portfolio_analyzer.cli.analyze_portfolio", return_value=self.result),
            patch(
                "portfolio_analyzer.cli._run_peer_discovery_agent",
                new=Mock(),
            ) as discovery_run,
            patch(
                "portfolio_analyzer.cli._run_financial_analyst",
                new=financial_run,
            ),
            patch(
                "portfolio_analyzer.cli._run_news_analyst",
                new=Mock(return_value=None),
            ),
            patch(
                "portfolio_analyzer.cli._run_risk_analyst",
                new=Mock(return_value=None),
            ),
            patch(
                "portfolio_analyzer.cli.asyncio.run",
                side_effect=[
                    ((suggestion,), ()),
                    self.financial_analysis,
                    self.news_analysis,
                    self.risk_analysis,
                ],
            ),
        ):
            output = StringIO()
            with redirect_stdout(output):
                status = cli.main(["portfolio.csv"])

        self.assertEqual(status, 0)
        fundamentals_provider.get_company_fundamentals.assert_called_once_with("BBB")
        self.assertEqual(
            financial_run.call_args.kwargs["peer_suggestions"],
            (suggestion,),
        )
        self.assertIn("Automatically Identified Potential Competitors", output.getvalue())
        self.assertIn("Selected by Financial Analyst.", output.getvalue())
        discovery_run.assert_called_once()

    def test_cli_renders_partial_report_after_news_analyst_error(self) -> None:
        with (
            patch("portfolio_analyzer.cli.load_portfolio_csv"),
            patch("portfolio_analyzer.cli.resolve_yahoo_symbols", return_value={}),
            patch("portfolio_analyzer.cli.YahooFinanceProvider"),
            patch("portfolio_analyzer.cli.YahooFinanceFundamentalsProvider"),
            patch("portfolio_analyzer.cli.YahooFinanceNewsProvider"),
            patch("portfolio_analyzer.cli.analyze_portfolio", return_value=self.result),
            patch(
                "portfolio_analyzer.cli._run_peer_discovery_agent",
                new=Mock(),
            ),
            patch(
                "portfolio_analyzer.cli._run_financial_analyst",
                new=Mock(return_value=None),
            ),
            patch(
                "portfolio_analyzer.cli._run_news_analyst",
                new=Mock(
                    side_effect=cli.AgentResponseError(
                        "required tool call missing."
                    )
                ),
            ),
            patch(
                "portfolio_analyzer.cli._run_risk_analyst",
                new=Mock(return_value=None),
            ),
            patch(
                "portfolio_analyzer.cli.asyncio.run",
                side_effect=[
                    ((), ()),
                    self.financial_analysis,
                    self.risk_analysis,
                ],
            ),
        ):
            output = StringIO()
            with redirect_stdout(output):
                status = cli.main(["portfolio.csv"])

        self.assertEqual(status, 1)
        self.assertIn("This report is partial", output.getvalue())
        self.assertIn("News Analyst failed: required tool call missing.", output.getvalue())
        self.assertIn("Risk Analyst Interpretation", output.getvalue())


if __name__ == "__main__":
    unittest.main()
