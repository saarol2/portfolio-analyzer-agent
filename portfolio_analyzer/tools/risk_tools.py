"""Tools owned by the Risk Analyst: deterministic portfolio and scenario risk."""

from decimal import Decimal
from typing import Callable

from google.adk.tools import ToolContext

from ..analytics.metrics import (
    PortfolioAnalyticsError,
    PortfolioRisk,
    PortfolioValuation,
    calculate_analysis,
)
from ..data.fundamentals import FundamentalsError
from ..data.service import AnalysisDataUnavailable, MarketDataService
from . import state as st

NOT_REPORTED = "Not reported"
HISTORICAL_ONLY = (
    "Historical observations only: these describe what happened in the period "
    "shown, using today's weights, and are not predictions of future risk or "
    "account performance."
)


def _num(value: Decimal | float | None, digits: int = 2) -> float | None:
    return None if value is None else round(float(value), digits)


def _iso(value) -> str | None:
    return value.isoformat() if value else None


def build_risk_report(
    valuation: PortfolioValuation,
    risk: PortfolioRisk,
    sectors: dict[tuple[str, str], str],
    *,
    frequency: str,
    lookback: str,
    price_changes_percent: dict[str, Decimal] | None = None,
) -> dict[str, object]:
    """Merge valuation and risk results into one JSON-compatible dictionary."""
    shocks = {k.casefold(): v for k, v in (price_changes_percent or {}).items()}
    risk_by_key = {(h.symbol, h.exchange): h for h in risk.holdings}
    holdings = []
    sector_weights: dict[str, Decimal] = {}
    for holding in valuation.holdings:
        key = (holding.symbol, holding.exchange)
        sector = sectors.get(key, NOT_REPORTED)
        sector_weights[sector] = sector_weights.get(sector, Decimal("0")) + holding.allocation_percent
        r = risk_by_key[key]
        holdings.append(
            {
                "symbol": holding.symbol,
                "exchange": holding.exchange,
                "currency": holding.currency,
                "sector": sector,
                "quantity": str(holding.quantity),
                "assumed_price_change_percent": _num(shocks[holding.symbol.casefold()])
                if holding.symbol.casefold() in shocks else None,
                "weight_percent": _num(holding.allocation_percent),
                "market_value_base": _num(holding.market_value_base),
                "annualized_volatility_percent": _num(r.annualized_volatility_percent),
                "maximum_drawdown_percent": _num(r.maximum_drawdown_percent),
                "history_start": _iso(r.start_date),
                "history_end": _iso(r.end_date),
                "return_observations": r.observations,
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
            "history_start": _iso(risk.start_date),
            "history_end": _iso(risk.end_date),
            "return_observations": risk.observations,
            "methodology": risk.methodology,
        },
        "risk_contributions": _contributions_report(risk),
        "correlations": [
            {
                "pair": f"{c.first_symbol}/{c.second_symbol}",
                "correlation": _num(c.correlation, 3),
                "history_start": _iso(c.start_date),
                "history_end": _iso(c.end_date),
                "return_observations": c.observations,
            }
            for c in risk.correlations
        ],
        "history": {"frequency": frequency, "requested_lookback": lookback, "note": HISTORICAL_ONLY},
        "warnings": list(risk.warnings),
    }


CONTRIBUTION_NOTES = (
    "Contribution to portfolio risk is calculated from the covariance of daily returns and today's weights, so it "
    "includes correlations: a holding's contribution = its weight x its covariance with the whole portfolio. "
    "contribution_percent adds up to 100 and contribution_to_volatility_percent adds up to the portfolio's "
    "annualized volatility.",
    "Standalone volatility is how much a stock moves on its own; a stock with high standalone volatility can contribute "
    "little (small weight, or low correlation with the rest) and a calmer stock can contribute a lot (large weight, "
    "moves with the rest). Rank risk drivers by contribution_percent, never by standalone volatility or weight alone.",
    "Maximum drawdown is a historical peak-to-trough fall of one stock; it is not that stock's contribution to today's "
    "portfolio risk. Low correlation reduces risk in this historical sample but is not a guaranteed hedge: correlations "
    "change over time and tend to rise in market stress, and diversification depends on the whole portfolio.",
)


def _contributions_report(risk: PortfolioRisk) -> dict[str, object]:
    if not risk.contributions:
        return {
            "available": False,
            "limitation": "Too little shared return history to estimate the covariance, so contributions to portfolio "
                          "risk could not be calculated; do not rank holdings by contribution.",
        }
    return {
        "available": True,
        "method": "Euler allocation of portfolio variance from the covariance of daily returns (dates shared by all holdings)",
        "history_start": _iso(risk.contribution_dates[0]),
        "history_end": _iso(risk.contribution_dates[1]),
        "ranking_most_to_least": [
            {
                "rank": rank,
                "symbol": c.symbol,
                "weight_percent": _num(c.weight_percent),
                "standalone_volatility_percent": _num(c.standalone_volatility_percent),
                "contribution_to_volatility_percent_points": _num(c.contribution_to_volatility_percent),
                "contribution_percent_of_total_risk": _num(c.contribution_percent),
                "correlation_with_portfolio": _num(c.correlation_with_portfolio, 3),
                "beta_to_portfolio": _num(c.beta_to_portfolio, 2),
            }
            for rank, c in enumerate(risk.contributions, start=1)
        ],
        "notes": list(CONTRIBUTION_NOTES),
    }


def _delta(after: float | None, before: float | None) -> float | None:
    return None if after is None or before is None else round(after - before, 2)


def scenario_notes(before: dict, after: dict) -> list[str]:
    """Plain-language caveats for a before/after comparison, derived from the numbers."""
    b, a = before["portfolio_risk"], after["portfolio_risk"]
    notes = [HISTORICAL_ONLY]
    vol = _delta(a["annualized_volatility_percent"], b["annualized_volatility_percent"])
    drawdown = _delta(a["maximum_drawdown_percent"], b["maximum_drawdown_percent"])
    # Drawdown is negative, so a same-sign change means one metric improved
    # while the other worsened.
    if vol and drawdown and vol * drawdown > 0:
        notes.append(
            "Volatility and maximum drawdown moved in opposite directions. They "
            "measure different things: volatility is the typical size of daily "
            "moves across the whole period, while maximum drawdown is the single "
            "largest peak-to-trough fall within it. A mix can have calmer days "
            "yet one deeper decline."
        )
    hhi = after["concentration"]["hhi"] - before["concentration"]["hhi"]
    if vol is not None and (hhi > 0) == (vol < 0) and hhi != 0 and vol != 0:
        notes.append(
            "Concentration (HHI) and volatility moved in opposite directions: "
            "volatility depends on which holdings are held and how they move "
            "together, not only on how evenly the weights are spread."
        )
    return notes


SHOCK_NOTES = (
    "A hypothetical price change is an instantaneous shock to today's values: it changes the number-of-shares-times-"
    "price values and therefore the portfolio weights (a stock that falls becomes a smaller weight, one that rises a "
    "larger weight). It does not change the share counts, the average purchase prices or the real portfolio.",
    "Volatility, drawdown and risk contributions after the shock are recalculated by applying the NEW weights to the "
    "SAME historical returns. They describe how a portfolio with those weights would have behaved historically; the "
    "shock itself is not added to the return history and nothing here predicts future risk. A lower recalculated "
    "historical volatility does not mean the portfolio has become inherently safer, and a price shock does not change "
    "the underlying stocks' future expected risk.",
)


def make_risk_tools(data: MarketDataService) -> list[Callable]:
    def _analyze(
        tool_context: ToolContext, scenario_id: str
    ) -> tuple[dict[str, object], dict[str, object], str | None]:
        """Return (report, snapshot retrieval metadata, scenario description)."""
        state = tool_context.state
        conversation_id = state[st.CONVERSATION_ID]
        original = st.load_portfolio(state)
        provider_symbols = st.load_provider_symbols(state)
        snapshot = data.get_snapshot(
            conversation_id, original, provider_symbols, state[st.BASE_CURRENCY]
        )
        description = None
        portfolio = original
        price_changes: dict[str, Decimal] = {}
        if scenario_id:
            description, portfolio = st.load_scenario(state, scenario_id)
            price_changes = st.load_scenario_price_changes(state, scenario_id)

        sectors: dict[tuple[str, str], str] = {}
        gaps: list[str] = []
        for holding in portfolio.holdings:
            key = (holding.symbol, holding.exchange)
            try:
                company = data.get_fundamentals(conversation_id, provider_symbols[key]).value
            except FundamentalsError as error:
                gaps.append(f"Sector unavailable for {holding.symbol}: {error}")
                sectors[key] = NOT_REPORTED
                continue
            sectors[key] = company.sector or NOT_REPORTED
            if company.sector is None:
                gaps.append(f"Yahoo Finance did not report a sector for {holding.symbol}.")
        valuation, risk = calculate_analysis(portfolio, snapshot.value, price_changes)
        report = build_risk_report(
            valuation, risk, sectors, frequency=data.interval, lookback=data.period,
            price_changes_percent=price_changes,
        )
        if price_changes:
            report["scenario_price_changes_percent"] = {k: str(v) for k, v in price_changes.items()}
            report["scenario_notes"] = list(SHOCK_NOTES)
        report["data_gaps"] = gaps + [f"Price data: {w}" for w in snapshot.value.warnings]
        return report, snapshot.metadata(), description

    def _error(error: Exception) -> dict:
        return {"status": "error", "message": str(error)}

    def get_portfolio_risk(scenario_id: str, tool_context: ToolContext) -> dict:
        """Calculate allocation, concentration and historical risk metrics.

        Everything is calculated in Python from daily prices: each holding's
        weight, sector, currency, annualized volatility and maximum drawdown;
        portfolio volatility and drawdown (today's weights applied to past
        returns); currency and sector allocation; concentration (HHI, effective
        number of holdings, largest holding); and pairwise correlations. Each
        metric carries its history_start/history_end dates and observation
        count; `history` gives the data frequency; `data_retrieval.retrieved_at`
        is when prices were downloaded. All of it is historical, not a forecast.

        Args:
            scenario_id: A hypothetical scenario id such as "s1", or an empty
                string for the user's real portfolio.
        """
        try:
            report, retrieval, description = _analyze(tool_context, scenario_id)
        except (AnalysisDataUnavailable, PortfolioAnalyticsError) as error:
            return _error(error)
        return {
            "status": "ok",
            "portfolio": "scenario: " + description if description else "original",
            "report": report,
            "data_retrieval": retrieval,
        }

    def compare_scenario_risk(scenario_id: str, tool_context: ToolContext) -> dict:
        """Compare the real portfolio with a hypothetical scenario.

        Returns the full risk report for both ("before" is the real portfolio,
        "after" is the scenario), calculated differences in volatility,
        drawdown, concentration and every holding weight, and
        `interpretation_notes` that must be passed on to the user.

        Args:
            scenario_id: Scenario id created by the Portfolio Manager, e.g. "s1".
        """
        try:
            before, retrieval, _ = _analyze(tool_context, "")
            after, _, description = _analyze(tool_context, scenario_id)
        except (AnalysisDataUnavailable, PortfolioAnalyticsError) as error:
            return _error(error)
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
                    a_risk["annualized_volatility_percent"], b_risk["annualized_volatility_percent"]
                ),
                "maximum_drawdown_percent": _delta(
                    a_risk["maximum_drawdown_percent"], b_risk["maximum_drawdown_percent"]
                ),
                "hhi": round(a_conc["hhi"] - b_conc["hhi"], 4),
                "effective_number_of_holdings": _delta(
                    a_conc["effective_number_of_holdings"], b_conc["effective_number_of_holdings"]
                ),
                "weight_percent_by_holding": {
                    symbol: _delta(weights_after.get(symbol, 0.0), weights_before.get(symbol, 0.0))
                    for symbol in sorted(set(weights_before) | set(weights_after))
                },
            },
            "total_market_value_change_base": _delta(after["total_market_value_base"], before["total_market_value_base"]),
            "interpretation_notes": scenario_notes(before, after) + (list(SHOCK_NOTES) if after.get("scenario_notes") else []),
            "data_retrieval": retrieval,
        }

    return [get_portfolio_risk, compare_scenario_risk]
