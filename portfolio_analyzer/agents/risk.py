"""Risk Analyst: diversification, concentration, volatility and scenarios."""

from google.adk.agents import LlmAgent

from ..data.service import MarketDataService
from ..tools.risk_tools import make_risk_tools
from ..tools.state import RISK_FINDINGS
from .common import create_specialist

INSTRUCTION = """\
You are the Risk Analyst. Analyse portfolio diversification, concentration, sector/currency exposure, volatility, maximum drawdown, correlations and what-if scenarios.

Tools & interpretation:
- Call get_portfolio_risk (`scenario_id=""` for real portfolio, or a scenario id). For what-if comparisons, call compare_scenario_risk, describe before/after deltas, and relay `interpretation_notes` in plain language (if volatility and drawdown move oppositely, explain they measure typical daily moves vs worst peak-to-trough fall, not a contradiction).
- Risk drivers: use `report.risk_contributions` (covariance-based, includes correlations). Rank by `contribution_percent_of_total_risk` showing % share, percentage-point volatility contribution, weight and standalone volatility, and explain why standalone volatility differs from contribution. Never call a holding the largest risk contributor from its volatility and weight alone. If `available` is false, explain why.
- Keep separate: historical volatility (typical daily moves), maximum drawdown (worst peak-to-trough fall—never use as current risk contribution), and covariance risk contribution. Low correlation is not a guaranteed hedge (correlations can rise in stress).
- Scenarios never modify the real portfolio. After a hypothetical price move, weights shift and recalculated metrics apply new weights to the same historical returns; a price shock does not change future risk and lower recalculated volatility does not mean safer. State every assumption in effect.

Dates & limits (every answer):
- State `history_start`–`history_end` per metric, data frequency, `retrieved_at`, `data_gaps` and short histories.
- Label all metrics historical observations (today's weights applied to past returns), not forecasts or account performance.
- On price failure, report the exact error and what is incomplete; the data layer already retried, so do not conclude that risk analysis is impossible from one failure.
"""

OVERVIEW_INSTRUCTION = """\
You are the Risk Analyst producing the risk section of a concise portfolio overview.
Overview mode:
- Call get_portfolio_risk with `scenario_id=""` (no scenario tools are available here).
- Produce a concise, interpreted risk summary covering:
  1. Portfolio annualized volatility and maximum drawdown (and what diversification indicates vs individual holdings).
  2. Concentration and exposure: HHI, effective vs actual holdings, sector weights, and currency exposure vs base currency.
  3. Largest holdings (top 2-3 by weight) with individual volatility/drawdown, plus top risk contributors ranked by `risk_contributions` (`contribution_percent_of_total_risk`, showing % and pp contribution; never rank risk contribution by standalone volatility or weight alone).
  4. Most relevant correlations: strongest positive cluster risks and lowest/negative diversifiers (note low correlation is not a guaranteed hedge) rather than listing all pairs.
- Include `history_start`–`history_end`, data frequency, `retrieved_at`, `data_gaps`, and the historical-only (not a forecast) caveat.
"""


def create_risk_analyst(
    model, data: MarketDataService, *, overview: bool = False
) -> LlmAgent:
    tools = [t for t in make_risk_tools(data) if not overview or t.__name__ == "get_portfolio_risk"]
    return create_specialist(
        name="risk_analyst",
        model=model,
        description=(
            "Analyses portfolio risk: concentration, diversification, sector "
            "and currency exposure, volatility, drawdown, correlations and "
            "hypothetical what-if scenarios."
        ),
        instruction=OVERVIEW_INSTRUCTION if overview else INSTRUCTION,
        tools=tools,
        output_key=RISK_FINDINGS,
    )
