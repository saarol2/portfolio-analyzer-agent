"""Tools owned by the Risk Analyst: deterministic portfolio and scenario risk."""

from decimal import Decimal
from typing import Callable

from google.adk.tools import ToolContext

from ..analytics import PortfolioRisk, PortfolioValuation
from ..data_service import MarketDataService, calculate_analysis
from ..fundamentals import FundamentalsError
from ..portfolio import Portfolio
from . import state as st

NOT_REPORTED = "Not reported"


def _num(value: Decimal | float | None, digits: int = 2) -> float | None:
    return None if value is None else round(float(value), digits)


def build_risk_report(
    portfolio: Portfolio,
    valuation: PortfolioValuation,
    risk: PortfolioRisk,
    sectors: dict[tuple[str, str], str],
) -> dict[str, object]:
    """Merge valuation and risk results into one JSON-compatible dictionary."""
    risk_by_key = {(h.symbol, h.exchange): h for h in risk.holdings}
    holdings = []
    sector_weights: dict[str, Decimal] = {}
    for holding in valuation.holdings:
        key = (holding.symbol, holding.exchange)
        sector = sectors.get(key, NOT_REPORTED)
        sector_weights[sector] = (
            sector_weights.get(sector, Decimal("0")) + holding.allocation_percent
        )
        holding_risk = risk_by_key.get(key)
        holdings.append(
            {
                "symbol": holding.symbol,
                "exchange": holding.exchange,
                "currency": holding.currency,
                "sector": sector,
                "quantity": str(holding.quantity),
                "weight_percent": _num(holding.allocation_percent),
                "market_value_base": _num(holding.market_value_base),
                "annualized_volatility_percent": _num(
                    holding_risk.annualized_volatility_percent if holding_risk else None
                ),
                "maximum_drawdown_percent": _num(
                    holding_risk.maximum_drawdown_percent if holding_risk else None
                ),
                "observations": holding_risk.observations if holding_risk else 0,
            }
        )
    holdings.sort(key=lambda h: -(h["weight_percent"] or 0))
    hhi = float(valuation.concentration_hhi)
    return {
        "base_currency": valuation.base_currency,
        "total_market_value_base": _num(valuation.total_market_value_base),
        "holdings": holdings,
        "currency_allocations": [
            {"currency": a.currency, "weight_percent": _num(a.allocation_percent)}
            for a in valuation.currency_allocations
        ],
        "sector_allocations": [
            {"sector": s, "weight_percent": _num(w)}
            for s, w in sorted(sector_weights.items(), key=lambda i: -i[1])
        ],
        "concentration": {
            "hhi": round(hhi, 4),
            "effective_number_of_holdings": round(1 / hhi, 2) if hhi else None,
            "largest_holding": holdings[0]["symbol"],
            "largest_weight_percent": holdings[0]["weight_percent"],
        },
        "portfolio_risk": {
            "annualized_volatility_percent": _num(risk.annualized_volatility_percent),
            "maximum_drawdown_percent": _num(risk.maximum_drawdown_percent),
            "observations": risk.observations,
            "methodology": risk.methodology,
        },
        "correlations": [
            {
                "pair": f"{c.first_symbol}/{c.second_symbol}",
                "correlation": _num(c.correlation, 3),
                "observations": c.observations,
            }
            for c in risk.correlations
        ],
        "warnings": list(risk.warnings),
    }


def _delta(after: float | None, before: float | None) -> float | None:
    return None if after is None or before is None else round(after - before, 2)


def make_risk_tools(data: MarketDataService) -> list[Callable]:
    def _analyze(
        tool_context: ToolContext, scenario_id: str
    ) -> tuple[dict[str, object], dict[str, object], str | None]:
        """Return (report, retrieval metadata, scenario description)."""
        state = tool_context.state
        conversation_id = state[st.CONVERSATION_ID]
        original = st.load_portfolio(state)
        snapshot = data.get_snapshot(
            conversation_id,
            original,
            st.load_provider_symbols(state),
            state[st.BASE_CURRENCY],
        )
        description = None
        portfolio = original
        if scenario_id:
            description, portfolio = st.load_scenario(state, scenario_id)

        provider_symbols = st.load_provider_symbols(state)
        sectors: dict[tuple[str, str], str] = {}
        for holding in portfolio.holdings:
            key = (holding.symbol, holding.exchange)
            try:
                company = data.get_fundamentals(
                    conversation_id, provider_symbols[key]
                ).value
                sectors[key] = company.sector or NOT_REPORTED
            except FundamentalsError:
                sectors[key] = NOT_REPORTED
        valuation, risk = calculate_analysis(portfolio, snapshot.value)
        report = build_risk_report(portfolio, valuation, risk, sectors)
        return report, snapshot.metadata(), description

    def get_portfolio_risk(scenario_id: str, tool_context: ToolContext) -> dict:
        """Calculate allocation, concentration and historical risk metrics.

        Returns, all calculated in Python from 1 year of daily prices: each
        holding's weight, sector, currency, annualized volatility and maximum
        drawdown; portfolio volatility and drawdown (current weights applied
        to historical returns, not account performance); currency and sector
        allocation; concentration (HHI, effective number of holdings,
        largest holding); and pairwise return correlations.

        Args:
            scenario_id: A hypothetical scenario id such as "s1", or an empty
                string for the user's real portfolio.
        """
        report, retrieval, description = _analyze(tool_context, scenario_id)
        return {
            "status": "ok",
            "portfolio": "scenario: " + description if description else "original",
            "report": report,
            "data_retrieval": retrieval,
        }

    def compare_scenario_risk(scenario_id: str, tool_context: ToolContext) -> dict:
        """Compare the real portfolio with a hypothetical scenario.

        Returns the full risk report for both ("before" is the real portfolio,
        "after" is the scenario) plus calculated differences in volatility,
        drawdown, concentration and every holding weight.

        Args:
            scenario_id: Scenario id created by the Portfolio Manager, e.g. "s1".
        """
        before, retrieval, _ = _analyze(tool_context, "")
        after, _, description = _analyze(tool_context, scenario_id)
        b_risk, a_risk = before["portfolio_risk"], after["portfolio_risk"]
        b_conc, a_conc = before["concentration"], after["concentration"]
        weights_before = {h["symbol"]: h["weight_percent"] for h in before["holdings"]}
        weights_after = {h["symbol"]: h["weight_percent"] for h in after["holdings"]}
        return {
            "status": "ok",
            "scenario": description,
            "before": before,
            "after": after,
            "differences_after_minus_before": {
                "annualized_volatility_percent": _delta(
                    a_risk["annualized_volatility_percent"],
                    b_risk["annualized_volatility_percent"],
                ),
                "maximum_drawdown_percent": _delta(
                    a_risk["maximum_drawdown_percent"],
                    b_risk["maximum_drawdown_percent"],
                ),
                "hhi": round(a_conc["hhi"] - b_conc["hhi"], 4),
                "effective_number_of_holdings": _delta(
                    a_conc["effective_number_of_holdings"],
                    b_conc["effective_number_of_holdings"],
                ),
                "weight_percent_by_holding": {
                    symbol: _delta(weights_after.get(symbol, 0.0), weights_before.get(symbol, 0.0))
                    for symbol in sorted(set(weights_before) | set(weights_after))
                },
            },
            "data_retrieval": retrieval,
        }

    return [get_portfolio_risk, compare_scenario_risk]
