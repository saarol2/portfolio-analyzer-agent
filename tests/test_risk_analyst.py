import unittest
from unittest.mock import patch

from portfolio_analyzer.analytics import (
    HoldingCorrelation,
    HoldingRisk,
    PortfolioRisk,
)
from portfolio_analyzer.risk_analyst import (
    RiskAnalysisDraft,
    RiskAnalysisValidationError,
    RiskFindingDraft,
    create_risk_analyst_agent,
    enrich_risk_analysis,
    serialize_portfolio_risk,
)


class RiskAnalystTests(unittest.TestCase):
    def setUp(self) -> None:
        self.risk = PortfolioRisk(
            base_currency="EUR",
            methodology="Current market-value weights applied to historical returns.",
            observations=252,
            annualized_volatility_percent=18.5,
            maximum_drawdown_percent=-22.0,
            holdings=(
                HoldingRisk(
                    symbol="AAA",
                    exchange="NYSE",
                    observations=252,
                    annualized_volatility_percent=20.0,
                    maximum_drawdown_percent=-25.0,
                ),
            ),
            correlations=(
                HoldingCorrelation(
                    first_symbol="AAA",
                    second_symbol="BBB",
                    observations=250,
                    correlation=0.7,
                ),
            ),
            warnings=("Limited history for BBB.",),
        )

    def test_serializes_calculated_metrics_without_changing_values(self) -> None:
        payload = serialize_portfolio_risk(self.risk)

        self.assertEqual(payload["base_currency"], "EUR")
        self.assertEqual(payload["observations"], 252)
        self.assertEqual(payload["annualized_volatility_percent"], 18.5)
        self.assertEqual(payload["maximum_drawdown_percent"], -22.0)
        self.assertEqual(payload["holdings"][0]["symbol"], "AAA")
        self.assertEqual(payload["correlations"][0]["correlation"], 0.7)
        self.assertEqual(payload["warnings"], ["Limited history for BBB."])
        self.assertIn(
            {
                "metric": "portfolio_annualized_volatility_percent",
                "scope": "portfolio",
                "value": 18.5,
            },
            payload["available_metrics"],
        )

    def test_accepts_the_model_response_shape_with_string_limitations(self) -> None:
        response = (
            '{"summary":"Risk summary.",'
            '"key_observations":['
            '{"metric":"portfolio_annualized_volatility_percent",'
            '"scope":"portfolio","interpretation":"Historical variability."},'
            '{"metric":"correlation","scope":"AAA/BBB",'
            '"interpretation":"The returns moved in a similar direction."}],'
            '"limitations":"Historical metrics do not predict future returns."}'
        )

        draft = RiskAnalysisDraft.model_validate_json(response)

        self.assertEqual(
            draft.limitations,
            "Historical metrics do not predict future returns.",
        )

    def test_enrichment_uses_exact_values_from_deterministic_risk_result(self) -> None:
        draft = RiskAnalysisDraft(
            summary="The metrics show differing portfolio and holding risk.",
            key_observations=[
                RiskFindingDraft(
                    metric="portfolio_annualized_volatility_percent",
                    scope="portfolio",
                    interpretation="This reflects variation in historical returns.",
                ),
                RiskFindingDraft(
                    metric="correlation",
                    scope="AAA/BBB",
                    interpretation="These returns tended to move in the same direction.",
                ),
            ],
            limitations="Historical risk does not predict future returns.",
        )

        result = enrich_risk_analysis(draft, self.risk)

        self.assertEqual(result.key_observations[0].value, 18.5)
        self.assertEqual(result.key_observations[1].value, 0.7)
        self.assertEqual(result.key_observations[1].scope, "AAA/BBB")

    def test_rejects_findings_for_metrics_not_present_in_the_run(self) -> None:
        draft = RiskAnalysisDraft(
            summary="The risk metrics are limited.",
            key_observations=[
                RiskFindingDraft(
                    metric="portfolio_annualized_volatility_percent",
                    scope="OTHER",
                    interpretation="This is a numerical observation.",
                ),
                RiskFindingDraft(
                    metric="correlation",
                    scope="AAA/BBB",
                    interpretation="This describes paired historical returns.",
                ),
            ],
            limitations="The dataset has a limited historical window.",
        )

        with self.assertRaises(RiskAnalysisValidationError):
            enrich_risk_analysis(draft, self.risk)

    def test_creates_adk_agent_with_tool_and_json_output_instructions(self) -> None:
        with patch(
            "portfolio_analyzer.risk_analyst.create_lehmus_model",
            return_value="openai/test-model",
        ):
            agent = create_risk_analyst_agent(self.risk)

        self.assertEqual(agent.name, "risk_analyst")
        self.assertEqual(len(agent.tools), 1)
        self.assertIsNone(agent.output_schema)
        self.assertIn("Do not recommend buying", agent.instruction)
        self.assertIn("Return only valid JSON", agent.instruction)


if __name__ == "__main__":
    unittest.main()
