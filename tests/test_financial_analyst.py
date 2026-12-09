import unittest
from dataclasses import replace
from datetime import date, datetime, timezone
from decimal import Decimal
from types import MappingProxyType
from unittest.mock import patch

from portfolio_analyzer.financial_analyst import (
    FinancialAnalysisDraft,
    FinancialAnalysisValidationError,
    FinancialFindingDraft,
    FinancialPeerComparisonDraft,
    FinancialPeerSelectionDraft,
    create_financial_analyst_agent,
    enrich_financial_analysis,
    serialize_fundamentals_batch,
)
from portfolio_analyzer.fundamentals import (
    CompanyFundamentals,
    FundamentalMetric,
)
from portfolio_analyzer.peer_discovery import PeerSuggestionDraft


class FinancialAnalystTests(unittest.TestCase):
    def setUp(self) -> None:
        self.company = CompanyFundamentals(
            provider_symbol="EXM",
            company_name="Example Corp",
            sector="Technology",
            industry="Software",
            quote_currency="USD",
            financial_currency="USD",
            metrics=MappingProxyType(
                {
                    "revenue_ttm": FundamentalMetric(
                        name="revenue_ttm",
                        value=Decimal("2500000000"),
                        unit="currency",
                        currency="USD",
                        period="trailing_12_months",
                        period_end=date(2025, 3, 31),
                        source_field="totalRevenue",
                    ),
                    "forward_pe": FundamentalMetric(
                        name="forward_pe",
                        value=Decimal("19.0"),
                        unit="ratio",
                        currency=None,
                        period="forward",
                        period_end=None,
                        source_field="forwardPE",
                    ),
                }
            ),
            source="test provider",
            fetched_at=datetime(2025, 4, 1, tzinfo=timezone.utc),
            warnings=("Cash-flow data is unavailable.",),
        )

    def test_serializes_company_batch_with_period_currency_and_source(self) -> None:
        payload = serialize_fundamentals_batch((self.company,))

        company = payload["companies"][0]
        self.assertEqual(company["provider_symbol"], "EXM")
        self.assertEqual(company["quote_currency"], "USD")
        self.assertEqual(company["financial_currency"], "USD")
        self.assertEqual(company["metrics"][0]["period"], "trailing_12_months")
        self.assertEqual(company["metrics"][0]["currency"], "USD")
        self.assertEqual(company["warnings"], ["Cash-flow data is unavailable."])

    def test_attaches_exact_source_values_to_model_findings(self) -> None:
        draft = FinancialAnalysisDraft(
            summary="The supplied metrics describe historical performance and valuation.",
            findings=[
                FinancialFindingDraft(
                    provider_symbol="EXM",
                    metric="revenue_ttm",
                    interpretation="This is reported trailing-twelve-month revenue.",
                ),
                FinancialFindingDraft(
                    provider_symbol="EXM",
                    metric="forward_pe",
                    interpretation="This valuation multiple is based on forward estimates.",
                ),
            ],
            limitations="Yahoo Finance coverage can be incomplete.",
        )

        result = enrich_financial_analysis(draft, (self.company,))

        findings = result.companies[0].findings
        self.assertEqual(findings[0].value, "2500000000")
        self.assertEqual(findings[0].currency, "USD")
        self.assertEqual(findings[0].period_end, "2025-03-31")
        self.assertEqual(findings[1].value, "19.0")
        self.assertEqual(findings[1].currency, None)
        self.assertEqual(result.companies[0].available_metric_count, 2)

    def test_rejects_findings_for_unknown_companies(self) -> None:
        draft = FinancialAnalysisDraft(
            summary="Metrics summary.",
            findings=[
                FinancialFindingDraft(
                    provider_symbol="UNKNOWN",
                    metric="revenue_ttm",
                    interpretation="Revenue is unavailable.",
                ),
                FinancialFindingDraft(
                    provider_symbol="EXM",
                    metric="forward_pe",
                    interpretation="This is a forward multiple.",
                ),
            ],
            limitations="The dataset may be incomplete.",
        )

        with self.assertRaises(FinancialAnalysisValidationError):
            enrich_financial_analysis(draft, (self.company,))

    def test_rejects_omitting_a_company_with_available_metrics(self) -> None:
        other_company = replace(self.company, provider_symbol="OTHER")
        draft = FinancialAnalysisDraft(
            summary="The supplied metrics describe performance.",
            findings=[
                FinancialFindingDraft(
                    provider_symbol="EXM",
                    metric="revenue_ttm",
                    interpretation="Revenue indicates company scale.",
                ),
                FinancialFindingDraft(
                    provider_symbol="EXM",
                    metric="forward_pe",
                    interpretation="This is a forward valuation multiple.",
                ),
            ],
            limitations="Some data may be unavailable.",
        )

        with self.assertRaisesRegex(
            FinancialAnalysisValidationError,
            "omitted companies.*OTHER",
        ):
            enrich_financial_analysis(draft, (self.company, other_company))

    def test_reports_company_without_usable_metrics_with_zero_count(self) -> None:
        no_metrics_company = replace(
            self.company,
            provider_symbol="EMPTY",
            metrics=MappingProxyType({}),
        )
        draft = FinancialAnalysisDraft(
            summary="The available metrics are summarized.",
            findings=[
                FinancialFindingDraft(
                    provider_symbol="EXM",
                    metric="revenue_ttm",
                    interpretation="Revenue indicates company scale.",
                ),
                FinancialFindingDraft(
                    provider_symbol="EXM",
                    metric="forward_pe",
                    interpretation="This is a forward valuation multiple.",
                ),
            ],
            limitations="No metrics were available for one company.",
        )

        result = enrich_financial_analysis(
            draft,
            (self.company, no_metrics_company),
        )

        empty_result = result.companies[1]
        self.assertEqual(empty_result.provider_symbol, "EMPTY")
        self.assertEqual(empty_result.available_metric_count, 0)
        self.assertEqual(empty_result.findings, [])

    def test_enriches_only_selected_compatible_peer_comparisons(self) -> None:
        peer = replace(
            self.company,
            provider_symbol="PEER",
            company_name="The Procter & Gamble Company",
            metrics=MappingProxyType(
                {
                    "revenue_ttm": replace(
                        self.company.metrics["revenue_ttm"],
                        value=Decimal("2000000000"),
                    ),
                    "forward_pe": replace(
                        self.company.metrics["forward_pe"],
                        value=Decimal("21.0"),
                    ),
                }
            ),
        )
        draft = FinancialAnalysisDraft(
            summary="The companies report comparable metrics.",
            findings=[
                FinancialFindingDraft(
                    provider_symbol="EXM",
                    metric="revenue_ttm",
                    interpretation="Revenue describes reported company scale.",
                )
            ],
            peer_selections=[
                FinancialPeerSelectionDraft(
                    subject_provider_symbol="EXM",
                    peer_provider_symbol="PEER",
                    rationale="The retrieved profiles show overlapping products.",
                )
            ],
            peer_comparisons=[
                FinancialPeerComparisonDraft(
                    subject_provider_symbol="EXM",
                    peer_provider_symbol="PEER",
                    metric="revenue_ttm",
                    interpretation="The subject reports a higher revenue value.",
                )
            ],
            limitations="Peer values may cover different fiscal year-end dates.",
        )

        result = enrich_financial_analysis(
            draft,
            (self.company,),
            peer_fundamentals=(peer,),
            peer_suggestions=(
                PeerSuggestionDraft(
                    subject_provider_symbol="EXM",
                    peer_provider_symbol="PEER",
                    suggested_company_name="P&G",
                    rationale="Both sell business software.",
                ),
            ),
        )

        comparison = result.peer_comparisons[0]
        self.assertEqual(comparison.subject_value, "2500000000")
        self.assertEqual(comparison.peer_value, "2000000000")
        self.assertEqual(comparison.relative_position, "subject_higher")
        self.assertEqual(comparison.subject_source_field, "totalRevenue")
        self.assertEqual(
            result.peer_selections[0].discovery_rationale,
            "Both sell business software.",
        )
        self.assertEqual(
            result.peer_selections[0].peer_company_name,
            "The Procter & Gamble Company",
        )

    def test_fills_missing_selected_peer_comparison_with_transparent_fallback(
        self,
    ) -> None:
        peer = replace(
            self.company,
            provider_symbol="PEER",
            company_name="Peer Corp",
        )
        draft = FinancialAnalysisDraft(
            summary="Company summary.",
            findings=[
                FinancialFindingDraft(
                    provider_symbol="EXM",
                    metric="revenue_ttm",
                    interpretation="Revenue is available.",
                )
            ],
            peer_selections=[
                FinancialPeerSelectionDraft(
                    subject_provider_symbol="EXM",
                    peer_provider_symbol="PEER",
                    rationale="The profiles show product overlap.",
                )
            ],
            limitations="Peer data may be incomplete.",
        )

        result = enrich_financial_analysis(
            draft,
            (self.company,),
            peer_fundamentals=(peer,),
            peer_suggestions=(
                PeerSuggestionDraft(
                    subject_provider_symbol="EXM",
                    peer_provider_symbol="PEER",
                    suggested_company_name="Peer Corp",
                    rationale="Both operate in software.",
                ),
            ),
        )

        self.assertEqual(len(result.peer_comparisons), 1)
        comparison = result.peer_comparisons[0]
        self.assertEqual(comparison.metric, "revenue_ttm")
        self.assertEqual(comparison.relative_position, "equal")
        self.assertIn("Deterministic fallback:", comparison.interpretation)
        self.assertIn(
            "same revenue (TTM) value as the peer",
            comparison.interpretation,
        )
        self.assertIn(
            "does not establish which company is performing better",
            comparison.interpretation,
        )

    def test_rejects_a_peer_not_returned_by_discovery(self) -> None:
        draft = FinancialAnalysisDraft(
            summary="Company summary.",
            findings=[
                FinancialFindingDraft(
                    provider_symbol="EXM",
                    metric="revenue_ttm",
                    interpretation="Revenue indicates company scale.",
                )
            ],
            peer_selections=[
                FinancialPeerSelectionDraft(
                    subject_provider_symbol="EXM",
                    peer_provider_symbol="PEER",
                    rationale="The profiles show product overlap.",
                )
            ],
            limitations="Peer data may be incomplete.",
        )

        with self.assertRaisesRegex(
            FinancialAnalysisValidationError,
            "peer that was not suggested",
        ):
            enrich_financial_analysis(
                draft,
                (self.company,),
                peer_fundamentals=(
                    replace(
                        self.company,
                        provider_symbol="PEER",
                        company_name="Peer Corp",
                    ),
                ),
            )



    def test_creates_one_batched_tool_agent_without_schema_mode(self) -> None:
        with patch(
            "portfolio_analyzer.financial_analyst.create_lehmus_model",
            return_value="openai/test-model",
        ):
            agent = create_financial_analyst_agent((self.company,))

        self.assertEqual(agent.name, "financial_analyst")
        self.assertEqual(len(agent.tools), 1)
        self.assertIsNone(agent.output_schema)
        self.assertIn("exactly once", agent.instruction)
        self.assertIn("For every portfolio holding", agent.instruction)
        self.assertIn("not geographic markets", agent.instruction)
        self.assertIn("corresponding finding", agent.instruction)
        self.assertIn("AI-suggested candidates", agent.instruction)
        self.assertIn("peer_comparisons array", agent.instruction)
        self.assertIn("peer_selections array", agent.instruction)
        self.assertIn("Never select a symbol absent from", agent.instruction)


if __name__ == "__main__":
    unittest.main()
