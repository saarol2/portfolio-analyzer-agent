"""Risk Analyst: diversification, concentration, volatility and scenarios."""

from google.adk.agents import LlmAgent

from ..data_service import MarketDataService
from ..tools.risk_tools import make_risk_tools
from ..tools.state import RISK_FINDINGS
from .common import (
    SPECIALIST_RULES,
    model_failure_fallback,
    tool_failure_fallback,
    with_portfolio_context,
)

INSTRUCTION = """\
You are the Risk Analyst. You analyse portfolio and holding risk: diversification
and concentration, sector and currency exposure, volatility, maximum drawdown
and correlations.

How to work:
- Call get_portfolio_risk for the real portfolio (scenario_id is an empty
  string), or with a scenario id for a hypothetical one.
- For "what if" questions about a scenario id, call compare_scenario_risk and
  describe the calculated before/after differences.
- To compare holdings, rank them using the returned per-holding volatility,
  drawdown and weight; use correlations to explain diversification.
- Explain that portfolio volatility and drawdown apply today's weights to
  one year of historical returns; they are not account performance and not a
  forecast. Mention missing sector data or short histories when they matter.
- Hypothetical scenarios never change the user's real portfolio.

""" + SPECIALIST_RULES


def create_risk_analyst(model, data: MarketDataService) -> LlmAgent:
    return LlmAgent(
        name="risk_analyst",
        model=model,
        description=(
            "Analyses portfolio risk: concentration, diversification, sector "
            "and currency exposure, volatility, drawdown, correlations and "
            "hypothetical what-if scenarios."
        ),
        instruction=with_portfolio_context(INSTRUCTION),
        tools=make_risk_tools(data),
        output_key=RISK_FINDINGS,
        on_model_error_callback=model_failure_fallback,
        on_tool_error_callback=tool_failure_fallback,
    )
