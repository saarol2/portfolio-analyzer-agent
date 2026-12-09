"""ADK worker that interprets deterministic portfolio risk metrics."""

from typing import Literal, TypedDict

from google.adk.agents import Agent
from pydantic import BaseModel

from .analytics import PortfolioRisk
from .llm import create_lehmus_model

RiskMetric = Literal[
    "portfolio_annualized_volatility_percent",
    "portfolio_maximum_drawdown_percent",
    "holding_annualized_volatility_percent",
    "holding_maximum_drawdown_percent",
    "correlation",
]


class RiskMetricValue(TypedDict):
    metric: RiskMetric
    scope: str
    value: float | None


class RiskFindingDraft(BaseModel):
    metric: RiskMetric
    scope: str
    interpretation: str


class RiskAnalysisDraft(BaseModel):
    summary: str
    key_observations: list[RiskFindingDraft]
    limitations: str


class RiskFinding(BaseModel):
    metric: RiskMetric
    scope: str
    value: float | None
    interpretation: str


class RiskAnalysis(BaseModel):
    summary: str
    key_observations: list[RiskFinding]
    limitations: str


class RiskAnalysisValidationError(ValueError):
    """Raised when a model finding does not match calculated risk metrics."""


def _available_metrics(
    risk: PortfolioRisk,
) -> list[RiskMetricValue]:
    metrics: list[RiskMetricValue] = [
        {
            "metric": "portfolio_annualized_volatility_percent",
            "scope": "portfolio",
            "value": risk.annualized_volatility_percent,
        },
        {
            "metric": "portfolio_maximum_drawdown_percent",
            "scope": "portfolio",
            "value": risk.maximum_drawdown_percent,
        },
    ]
    for holding in risk.holdings:
        scope = f"{holding.symbol}/{holding.exchange}"
        metrics.extend(
            (
                {
                    "metric": "holding_annualized_volatility_percent",
                    "scope": scope,
                    "value": holding.annualized_volatility_percent,
                },
                {
                    "metric": "holding_maximum_drawdown_percent",
                    "scope": scope,
                    "value": holding.maximum_drawdown_percent,
                },
            )
        )
    metrics.extend(
        {
            "metric": "correlation",
            "scope": f"{item.first_symbol}/{item.second_symbol}",
            "value": item.correlation,
        }
        for item in risk.correlations
    )
    return metrics


def serialize_portfolio_risk(risk: PortfolioRisk) -> dict[str, object]:
    """Convert calculated risk metrics into a JSON-compatible tool result."""
    return {
        "base_currency": risk.base_currency,
        "methodology": risk.methodology,
        "observations": risk.observations,
        "annualized_volatility_percent": risk.annualized_volatility_percent,
        "maximum_drawdown_percent": risk.maximum_drawdown_percent,
        "holdings": [
            {
                "symbol": holding.symbol,
                "exchange": holding.exchange,
                "observations": holding.observations,
                "annualized_volatility_percent": (
                    holding.annualized_volatility_percent
                ),
                "maximum_drawdown_percent": holding.maximum_drawdown_percent,
            }
            for holding in risk.holdings
        ],
        "correlations": [
            {
                "first_symbol": correlation.first_symbol,
                "second_symbol": correlation.second_symbol,
                "observations": correlation.observations,
                "correlation": correlation.correlation,
            }
            for correlation in risk.correlations
        ],
        "warnings": list(risk.warnings),
        "available_metrics": _available_metrics(risk),
    }


def enrich_risk_analysis(
    draft: RiskAnalysisDraft,
    risk: PortfolioRisk,
) -> RiskAnalysis:
    """Attach verified numeric values to model-selected observations."""
    values = {
        (item["metric"], item["scope"]): item["value"]
        for item in _available_metrics(risk)
    }
    findings: list[RiskFinding] = []
    for item in draft.key_observations:
        key = (item.metric, item.scope)
        if key not in values:
            raise RiskAnalysisValidationError(
                f"Risk Analyst referenced unavailable metric/scope: {key!r}."
            )
        findings.append(
            RiskFinding(
                metric=item.metric,
                scope=item.scope,
                value=values[key],
                interpretation=item.interpretation,
            )
        )
    if len(findings) < 2:
        raise RiskAnalysisValidationError(
            "Risk Analyst must provide at least two metric findings."
        )
    return RiskAnalysis(
        summary=draft.summary,
        key_observations=findings,
        limitations=draft.limitations,
    )


def create_risk_analyst_agent(risk: PortfolioRisk) -> Agent:
    """Create a worker that interprets supplied metrics without recalculating."""

    def get_portfolio_risk_metrics() -> dict[str, object]:
        """Return the deterministic risk metrics prepared for this analysis."""
        return serialize_portfolio_risk(risk)

    return Agent(
        name="risk_analyst",
        model=create_lehmus_model(),
        description="Interprets calculated company and portfolio risk metrics.",
        instruction=(
            "Call get_portfolio_risk_metrics exactly once. Return at least two "
            "specific findings, each selecting a metric and scope exactly as "
            "listed in available_metrics, and explain what that metric can and "
            "cannot indicate. Do not include generic filler or restate values "
            "in your interpretation. Python attaches the authoritative values. "
            "If a selected value is null or has limited observations, say it "
            "cannot be estimated reliably. Do not calculate or invent numbers "
            "or introduce external facts. Explain that portfolio risk uses "
            "current weights and historical returns; it is not historical "
            "account performance. Do not recommend buying, selling, or holding "
            "securities, and do not give personalized financial advice. Return "
            "only valid JSON with a string summary, a key_observations array, "
            "and a string limitations field. Each observation must contain "
            "metric, scope, and interpretation. Do not use Markdown fences. "
            "Valid metric names are "
            "portfolio_annualized_volatility_percent, "
            "portfolio_maximum_drawdown_percent, "
            "holding_annualized_volatility_percent, "
            "holding_maximum_drawdown_percent, and correlation."
        ),
        tools=[get_portfolio_risk_metrics],
    )
