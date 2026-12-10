"""Conversation engine: builds the agent team and runs ADK sessions.

This module owns the ADK Runner and session service. It knows nothing about
the terminal; the CLI (or a test) only calls ``start`` and ``ask``.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from google.adk.plugins.base_plugin import BasePlugin
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from .agents import create_portfolio_manager
from .analytics.benchmark import BenchmarkChartData
from .charts import ChartDataError, ChartFile, render_benchmark_chart
from .data.service import MarketDataService
from .data.portfolio import load_portfolio_csv
from .data.symbols import load_symbol_map, resolve_yahoo_symbols
from .tools import state as st

DEFAULT_CHART_DIR = Path(__file__).resolve().parents[1] / "charts"
APP_NAME = "portfolio_analyzer"
USER_ID = "portfolio_user"

SUMMARY_METRICS = (
    ("Revenue growth", ("revenue_growth_fy", "revenue_growth_latest_quarter_yoy")),
    ("Margin / ROE", ("operating_margin_ttm", "operating_margin_fy")),
    ("Free cash flow", ("free_cash_flow_ttm", "free_cash_flow_fy")),
    ("Valuation", ("trailing_pe", "forward_pe", "ev_to_ebitda_ttm")),
)


@dataclass(frozen=True)
class ToolCall:
    """One tool invocation, attributed to the agent that made it."""

    agent: str
    tool: str
    args: dict[str, Any]


class TraceRecorder(BasePlugin):
    """Records every tool call, including those inside nested specialists."""

    def __init__(self) -> None:
        super().__init__(name="trace_recorder")
        self.calls: list[ToolCall] = []

    async def before_tool_callback(self, *, tool, tool_args, tool_context):
        self.calls.append(ToolCall(tool_context.agent_name, tool.name, dict(tool_args)))
        return None


@dataclass
class TurnResult:
    text: str
    calls: list[ToolCall] = field(default_factory=list)
    unverified_links: list[str] = field(default_factory=list)  # links no tool retrieved
    charts: list[ChartFile] = field(default_factory=list)  # PNGs drawn after the turn
    chart_errors: list[str] = field(default_factory=list)

    @property
    def agents_consulted(self) -> list[str]:
        """Specialists the manager delegated to, in call order."""
        names = {"financial_analyst", "news_analyst", "risk_analyst", "full_portfolio_analysis"}
        return [c.tool for c in self.calls if c.agent == "portfolio_manager" and c.tool in names]


def _metric_display(company: dict[str, Any], names: tuple[str, ...]) -> str:
    figures = company.get("figures") or {}
    by_name = {
        figure["name"]: figure
        for group in figures.values()
        for figure in group
        if figure.get("name")
    }
    for name in names:
        figure = by_name.get(name)
        if figure and figure.get("display") and figure.get("basis"):
            return f"{figure['display']} ({figure['basis']})"
    return "N/A"


def _detailed_company_summaries(state: dict[str, Any]) -> str:
    """Render one complete, data-backed summary row per portfolio holding."""
    portfolio = state.get(st.PORTFOLIO) or []
    provider_symbols = state.get(st.PROVIDER_SYMBOLS) or {}
    result = state.get(st.DETAILED_FINANCIAL_RESULTS) or {}
    companies = {
        company["provider_symbol"]: company
        for company in result.get("companies", [])
        if company.get("provider_symbol")
    }
    rows = [
        "## Detailed Company Summaries",
        "",
        "| Holding | Revenue growth | Margin / ROE | Free cash flow | Valuation |",
        "|---|---|---|---|---|",
    ]
    for holding in portfolio:
        symbol = holding["symbol"]
        ticker = provider_symbols.get(f"{symbol}|{holding['exchange']}")
        company = companies.get(ticker, {})
        name = company.get("company_name")
        holding_label = ticker or symbol
        label = (
            f"{holding_label} ({name})"
            if name and name not in (symbol, holding_label)
            else holding_label
        )
        margin_metrics = (
            ("roe_ttm", "roe_fy")
            if company.get("analysis_profile") == "financial"
            else ("operating_margin_ttm", "operating_margin_fy")
        )
        valuation_metrics = (
            ("price_to_tangible_book", "price_to_book")
            if company.get("analysis_profile") == "financial"
            else ("trailing_pe", "forward_pe", "ev_to_ebitda_ttm")
        )
        values = (
            _metric_display(company, SUMMARY_METRICS[0][1]),
            _metric_display(company, margin_metrics),
            _metric_display(company, SUMMARY_METRICS[2][1])
            if company.get("analysis_profile") != "financial"
            else "N/A",
            _metric_display(company, valuation_metrics),
        )
        rows.append(
            "| "
            + " | ".join(
                value.replace("|", r"\|")
                for value in (label, *values)
            )
            + " |"
        )
    return "\n".join(rows)


def _replace_detailed_company_summaries(text: str, table: str) -> str:
    """Replace any model-written version with the complete tool-backed table."""
    lines = text.splitlines()
    result: list[str] = []
    skip_level: int | None = None
    for line in lines:
        heading = line.lstrip()
        level = len(heading) - len(heading.lstrip("#"))
        if skip_level is not None:
            if level and level <= skip_level:
                skip_level = None
            else:
                continue
        if level and heading[level:].strip().casefold() == "detailed company summaries":
            skip_level = level
            continue
        result.append(line)
    remaining = "\n".join(result).rstrip()
    return f"{remaining}\n\n{table}" if remaining else table


def _render_charts(
    items: list[object], directory: Path
) -> tuple[list[ChartFile], list[str]]:
    """Draw queued benchmark charts; one per benchmark and period (the last wins).

    A drawing failure is reported, never raised: the analysis text is still valid.
    """
    latest = {
        (item.benchmark_symbol, item.period): item
        for item in items
        if isinstance(item, BenchmarkChartData)
    }
    charts: list[ChartFile] = []
    errors: list[str] = []
    for item in latest.values():
        try:
            charts.append(render_benchmark_chart(item, directory))
        except (ChartDataError, OSError) as error:
            errors.append(f"Could not draw the {item.benchmark_name} chart: {error}")
    return charts, errors


class PortfolioChat:
    def __init__(
        self,
        *,
        model: Any = None,
        data: MarketDataService | None = None,
        chart_dir: str | Path | None = None,
    ) -> None:
        if model is None:
            from .llm import create_lehmus_model

            model = create_lehmus_model()
        self.chart_dir = Path(chart_dir) if chart_dir else DEFAULT_CHART_DIR
        self.data = data or MarketDataService()
        self._trace = TraceRecorder()
        self._sessions = InMemorySessionService()
        self._runner = Runner(
            agent=create_portfolio_manager(model, self.data),
            app_name=APP_NAME,
            session_service=self._sessions,
            plugins=[self._trace],
        )
        self._session_id: str | None = None

    async def start(
        self,
        portfolio_csv: str | Path,
        *,
        base_currency: str = "EUR",
        symbol_map: str | Path | None = None,
    ) -> None:
        """Begin a NEW conversation; nothing carries over from a previous one."""
        portfolio = load_portfolio_csv(portfolio_csv)
        overrides = load_symbol_map(symbol_map) if symbol_map else None
        provider_symbols = resolve_yahoo_symbols(portfolio, overrides)
        if self._session_id is not None:
            previous = await self.state()
            self.data.invalidate(previous.get(st.CONVERSATION_ID, ""))
        session = await self._sessions.create_session(
            app_name=APP_NAME,
            user_id=USER_ID,
            state=st.initial_state(portfolio, provider_symbols, base_currency),
        )
        self._session_id = session.id

    async def state(self) -> dict[str, Any]:
        session = await self._sessions.get_session(
            app_name=APP_NAME, user_id=USER_ID, session_id=self._session_id
        )
        return dict(session.state)

    async def ask(self, message: str) -> TurnResult:
        if self._session_id is None:
            raise RuntimeError("Call start() with a portfolio CSV first.")
        first_call = len(self._trace.calls)
        before = await self.state()
        researched_before = len(before.get(st.RESEARCH_LOG) or [])
        conversation_id = before.get(st.CONVERSATION_ID, "")
        self.data.take_chart_data(conversation_id)  # drop leftovers from a failed turn
        text = ""
        async for event in self._runner.run_async(
            user_id=USER_ID,
            session_id=self._session_id,
            new_message=types.Content(role="user", parts=[types.Part(text=message)]),
        ):
            if event.is_final_response() and event.content and event.author == "portfolio_manager":
                text = "".join(p.text or "" for p in event.content.parts or [] if not p.thought)
        state = await self.state()
        unverified = st.unverified_links(text, state) if text else []
        sources = st.research_section(text, state, researched_before)
        if sources:
            text = f"{text}\n\n{sources}" if text else sources
        calls = self._trace.calls[first_call:]
        if any(
            call.agent == "financial_analyst"
            and call.tool == "get_financial_analysis"
            and call.args.get("detail") == "detailed"
            for call in calls
        ):
            text = _replace_detailed_company_summaries(
                text, _detailed_company_summaries(state)
            )
        charts, chart_errors = _render_charts(
            self.data.take_chart_data(conversation_id), self.chart_dir
        )
        return TurnResult(
            text=text,
            calls=calls,
            unverified_links=unverified,
            charts=charts,
            chart_errors=chart_errors,
        )
