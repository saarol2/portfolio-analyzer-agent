"""Comprehensive analysis: parallel fan-out of the three specialists, then gather."""

from typing import AsyncGenerator

from google.adk.agents import BaseAgent, ParallelAgent, SequentialAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event
from google.genai import types

from ..data.service import MarketDataService
from ..tools import state as st
from .financial import create_financial_analyst
from .news import create_news_analyst
from .risk import create_risk_analyst

SECTIONS = (
    ("Financial Analyst", st.FINANCIAL_FINDINGS),
    ("News Analyst", st.NEWS_FINDINGS),
    ("Risk Analyst", st.RISK_FINDINGS),
)


class FindingsCollector(BaseAgent):
    """Deterministic last step: returns all three specialists' findings.

    AgentTool returns only the final event of a nested run, so without this
    step the Portfolio Manager would receive just one specialist's answer.
    A specialist that produced nothing is reported as missing, not skipped.
    """

    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
        sections = []
        for title, key in SECTIONS:
            text = ctx.session.state.get(key) or (
                "(No result: this specialist failed or returned nothing.)"
            )
            sections.append(f"## {title}\n{text}")
        yield Event(
            invocation_id=ctx.invocation_id,
            author=self.name,
            content=types.Content(
                role="model", parts=[types.Part(text="\n\n".join(sections))]
            ),
        )


def create_full_analysis(model, data: MarketDataService, *, fast_model=None) -> SequentialAgent:
    """ParallelAgent (independent specialists) followed by the collector."""
    specialist_fast = fast_model if fast_model is not None else model
    return SequentialAgent(
        name="full_portfolio_analysis",
        description=(
            "Runs the Financial, News and Risk analysts in parallel on the whole "
            "portfolio and returns all three sets of findings. Use for a "
            "comprehensive portfolio analysis only."
        ),
        sub_agents=[
            ParallelAgent(
                name="parallel_specialists",
                sub_agents=[
                    create_financial_analyst(specialist_fast, data, overview=True),
                    create_news_analyst(specialist_fast, data, overview=True),
                    create_risk_analyst(specialist_fast, data, overview=True),
                ],
            ),
            FindingsCollector(name="findings_collector"),
        ],
    )
