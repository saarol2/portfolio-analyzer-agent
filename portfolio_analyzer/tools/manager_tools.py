"""Tools owned by the Portfolio Manager: portfolio inspection and scenarios."""

from decimal import Decimal, InvalidOperation
from dataclasses import replace
from typing import Callable

from google.adk.tools import ToolContext

from ..analytics.metrics import PortfolioAnalyticsError, calculate_valuation
from ..data.portfolio import Portfolio
from ..data.service import AnalysisDataUnavailable, MarketDataService
from . import state as st

ACTIONS = ("set_quantity", "change_percent", "remove")


def apply_changes(
    portfolio: Portfolio, changes: list[dict[str, str]]
) -> Portfolio:
    """Return a NEW portfolio with the changes applied; the input is untouched."""
    holdings = {h.symbol.casefold(): h for h in portfolio.holdings}
    updated = dict(holdings)
    touched: set[str] = set()
    for change in changes:
        name = change.get("symbol", "")
        symbol = name.strip().casefold()
        action = change.get("action", "").strip()
        if symbol not in holdings:
            raise ValueError(
                f"{name!r} is not a holding. Holdings: "
                + ", ".join(h.symbol for h in portfolio.holdings)
                + "."
            )
        if symbol in touched:
            raise ValueError(f"{name} is changed more than once.")
        if action not in ACTIONS:
            raise ValueError(f"Unknown action {action!r}; use one of {ACTIONS}.")
        touched.add(symbol)
        if action == "remove":
            del updated[symbol]
            continue
        try:
            value = Decimal(str(change.get("value", "")).strip())
        except InvalidOperation:
            raise ValueError(f"Invalid value {change.get('value')!r} for {name}.")
        current = holdings[symbol]
        quantity = (
            value
            if action == "set_quantity"
            else current.quantity * (Decimal(100) + value) / Decimal(100)
        )
        if quantity <= 0:
            raise ValueError(
                f"{name} would end with a non-positive quantity; "
                "use the 'remove' action instead."
            )
        updated[symbol] = replace(current, quantity=quantity)
    result = tuple(
        updated[h.symbol.casefold()]
        for h in portfolio.holdings
        if h.symbol.casefold() in updated
    )
    if not result:
        raise ValueError("A scenario must keep at least one holding.")
    return Portfolio(holdings=result)


def make_manager_tools(data: MarketDataService) -> list[Callable]:
    def get_portfolio_valuation(tool_context: ToolContext) -> dict:
        """Calculate current portfolio market value without running risk analysis.

        Uses each holding's latest daily close and current FX rate to the
        portfolio base currency. Returns the total and per-holding values.
        """
        state = tool_context.state
        if not st.has_portfolio(state):
            return {"status": "error", "message": "No portfolio is loaded."}
        try:
            snapshot = data.get_snapshot(
                state[st.CONVERSATION_ID],
                st.load_portfolio(state),
                st.load_provider_symbols(state),
                state[st.BASE_CURRENCY],
            )
            valuation = calculate_valuation(
                snapshot.value.portfolio,
                snapshot.value.price_histories,
                snapshot.value.current_fx_rates_to_base,
                base_currency=snapshot.value.base_currency,
            )
        except (AnalysisDataUnavailable, PortfolioAnalyticsError) as error:
            return {"status": "error", "message": str(error)}
        return {
            "status": "ok",
            "base_currency": valuation.base_currency,
            "total_market_value_base": round(
                float(valuation.total_market_value_base), 2
            ),
            "valuation_note": (
                "Point-in-time market value of the listed share quantities at "
                "the latest daily closes. Excludes dividends and cash balances; "
                "this is not total return."
            ),
            "holdings": [
                {
                    "symbol": holding.symbol,
                    "exchange": holding.exchange,
                    "quantity": str(holding.quantity),
                    "currency": holding.currency,
                    "latest_close_local": round(
                        float(holding.latest_close_local), 4
                    ),
                    "market_value_local": round(
                        float(holding.market_value_local), 2
                    ),
                    "market_value_base": round(
                        float(holding.market_value_base), 2
                    ),
                    "price_date": snapshot.value.price_histories[
                        (holding.symbol, holding.exchange)
                    ].latest.date.isoformat(),
                }
                for holding in valuation.holdings
            ],
            "data_retrieval": snapshot.metadata(),
            "warnings": list(snapshot.value.warnings),
        }

    def get_portfolio_overview(tool_context: ToolContext) -> dict:
        """Show the loaded portfolio, hypothetical scenarios and saved findings.

        This is the user's real, unmodified portfolio as loaded from the CSV
        (quantities and average cost only; no market data is fetched).
        """
        state = tool_context.state
        if not st.has_portfolio(state):
            return {"status": "error", "message": "No portfolio is loaded."}
        return {
            "status": "ok",
            "base_currency": state[st.BASE_CURRENCY],
            "holdings": state[st.PORTFOLIO],
            "scenarios": {
                sid: s["description"] for sid, s in (state.get(st.SCENARIOS) or {}).items()
            },
            "specialist_findings_available": {
                "financial": bool(state.get(st.FINANCIAL_FINDINGS)),
                "news": bool(state.get(st.NEWS_FINDINGS)),
                "risk": bool(state.get(st.RISK_FINDINGS)),
            },
        }

    def create_scenario(
        description: str, changes: list[dict[str, str]], tool_context: ToolContext
    ) -> dict:
        """Create a hypothetical portfolio without changing the real one.

        Afterwards ask the Risk Analyst to analyse or compare it by scenario id.

        Args:
            description: Short description, e.g. "Reduce AMZN by 50%".
            changes: Each change is a dict with string values: "symbol" (a
                portfolio symbol such as "AMZN"), "action" (one of
                "set_quantity", "change_percent", "remove") and "value"
                (new share count for set_quantity; signed percent such as
                "-50" for change_percent; omitted for remove).
        """
        state = tool_context.state
        original = st.load_portfolio(state)
        try:
            scenario = apply_changes(original, changes)
        except ValueError as error:
            return {"status": "error", "message": str(error)}
        scenario_id = f"s{len(state.get(st.SCENARIOS) or {}) + 1}"
        st.save_scenario(state, scenario_id, description, scenario)
        after = {h.symbol: h.quantity for h in scenario.holdings}
        quantity_changes = {
            h.symbol: {"before": str(h.quantity), "after": str(after.get(h.symbol, 0))}
            for h in original.holdings
            if after.get(h.symbol, Decimal(0)) != h.quantity
        }
        return {
            "status": "ok",
            "scenario_id": scenario_id,
            "description": description,
            "quantity_changes": quantity_changes,
            "note": "The real portfolio is unchanged.",
        }

    def refresh_market_data(tool_context: ToolContext) -> dict:
        """Discard cached market data so specialists retrieve fresh data.

        Call this when the user explicitly asks for current or updated data,
        before consulting the specialists.
        """
        removed = data.invalidate(tool_context.state[st.CONVERSATION_ID])
        return {"status": "ok", "cleared_cache_entries": removed}

    return [
        get_portfolio_valuation,
        get_portfolio_overview,
        create_scenario,
        refresh_market_data,
    ]
