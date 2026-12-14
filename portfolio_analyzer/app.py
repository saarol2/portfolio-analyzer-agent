"""Conversation engine: builds the agent team and runs ADK sessions.

This module owns the ADK Runner and session service. It knows nothing about
the terminal; the CLI (or a test) only calls ``start`` and ``ask``.
"""

from dataclasses import dataclass, field
from pathlib import Path
import threading
from typing import Any

from google.adk.agents.run_config import RunConfig, ToolThreadPoolConfig
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from .agents import create_portfolio_manager
from .data.service import MarketDataService
from .data.portfolio import load_portfolio_csv
from .data.symbols import load_symbol_map, resolve_yahoo_symbols
from .timing import TimingCollector, TurnTiming, timing_enabled_from_env
from .tools import state as st

APP_NAME = "portfolio_analyzer"
USER_ID = "portfolio_user"

SUMMARY_METRICS = (
    ("Revenue growth", ("revenue_growth_ttm_yoy", "revenue_growth_fy", "revenue_growth_latest_quarter_yoy")),
    ("Margin / ROE", ("operating_margin_ttm", "operating_margin_fy")),
    ("Free cash flow", ("free_cash_flow_ttm", "free_cash_flow_fy")),
    ("Valuation", ("trailing_pe", "forward_pe", "ev_to_ebitda_ttm")),
)
NOT_AVAILABLE = "not available"


@dataclass(frozen=True)
class ToolCall:
    """One tool invocation, attributed to the agent that made it."""

    agent: str
    tool: str
    args: dict[str, Any]


class TraceRecorder(BasePlugin):
    """Records every tool call, and optionally per-model/tool timings."""

    def __init__(self, timing: TimingCollector | None = None) -> None:
        super().__init__(name="trace_recorder")
        self.calls: list[ToolCall] = []
        self._lock = threading.Lock()
        self._timing = timing

    @staticmethod
    def _model_key(callback_context: Any) -> str:
        agent = getattr(callback_context, "agent_name", "agent")
        inv = getattr(callback_context, "invocation_id", "")
        return f"{inv}:{agent}"

    @staticmethod
    def _tool_key(tool: Any, tool_context: Any) -> str:
        agent = getattr(tool_context, "agent_name", "agent")
        call_id = getattr(tool_context, "function_call_id", None) or id(tool_context)
        return f"{agent}:{tool.name}:{call_id}"

    async def before_model_callback(self, *, callback_context, llm_request):
        if self._timing and self._timing.enabled:
            self._timing.start_model(self._model_key(callback_context))
        return None

    async def after_model_callback(self, *, callback_context, llm_response):
        if self._timing and self._timing.enabled:
            content = getattr(llm_response, "content", None)
            parts = getattr(content, "parts", None) or []
            out_chars = sum(len(p.text or "") for p in parts if not getattr(p, "thought", False))
            thought_chars = sum(len(p.text or "") for p in parts if getattr(p, "thought", False))
            tool_calls = tuple(
                p.function_call.name
                for p in parts
                if getattr(p, "function_call", None) and p.function_call.name
            )
            self._timing.finish_model(
                self._model_key(callback_context),
                getattr(callback_context, "agent_name", "agent"),
                output_chars=out_chars,
                thought_chars=thought_chars,
                tool_calls=tool_calls,
            )
        return None

    async def on_model_error_callback(self, *, callback_context, llm_request, error):
        if self._timing and self._timing.enabled:
            self._timing.finish_model(
                self._model_key(callback_context),
                getattr(callback_context, "agent_name", "agent"),
                error=type(error).__name__,
            )
        return None

    async def before_tool_callback(self, *, tool, tool_args, tool_context):
        with self._lock:
            self.calls.append(ToolCall(tool_context.agent_name, tool.name, dict(tool_args)))
        if self._timing and self._timing.enabled:
            self._timing.start_tool(self._tool_key(tool, tool_context))
        return None

    async def after_tool_callback(self, *, tool, tool_args, tool_context, result):
        if self._timing and self._timing.enabled:
            self._timing.finish_tool(
                self._tool_key(tool, tool_context),
                tool_context.agent_name,
                tool.name,
            )
        return None

    async def on_tool_error_callback(self, *, tool, tool_args, tool_context, error):
        if self._timing and self._timing.enabled:
            self._timing.finish_tool(
                self._tool_key(tool, tool_context),
                tool_context.agent_name,
                tool.name,
                error=type(error).__name__,
            )
        return None


@dataclass
class TurnResult:
    text: str
    calls: list[ToolCall] = field(default_factory=list)
    unverified_links: list[str] = field(default_factory=list)  # links no tool retrieved
    timing: TurnTiming | None = None

    @property
    def agents_consulted(self) -> list[str]:
        """Specialists the manager delegated to, in call order."""
        names = {"financial_analyst", "news_analyst", "risk_analyst", "full_portfolio_analysis"}
        return [c.tool for c in self.calls if c.agent == "portfolio_manager" and c.tool in names]


def _metric_display(company: dict[str, Any], names: tuple[str, ...]) -> str | None:
    """The first available metric with its period, or None when the data source gave none
    (missing is never shown as zero)."""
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
    return None


def _summary_companies(state: dict[str, Any], since: int = 0) -> list[dict[str, Any]]:
    """Companies the financial analysis of this turn covered, in order and without duplicates.

    One company for a single-company analysis, the subject and its peers for a comparison and
    every holding for a whole-portfolio analysis."""
    companies: dict[str, dict[str, Any]] = {}
    for entry in (state.get(st.SUMMARY_LOG) or [])[since:]:
        for company in entry["companies"]:
            if company.get("provider_symbol"):
                companies[company["provider_symbol"]] = company
    if not companies:  # older state without a log: the last detailed analysis
        for company in (state.get(st.DETAILED_FINANCIAL_RESULTS) or {}).get("companies", []):
            if company.get("provider_symbol"):
                companies[company["provider_symbol"]] = company
    return list(companies.values())


def _fcf_summary_cell(company: dict[str, Any]) -> str | None:
    """Show TTM FCF, plus FY FCF alongside it when both exist and differ noticeably so FY vs TTM never look contradictory."""
    ttm = _metric_display(company, ("free_cash_flow_ttm",))
    fy = _metric_display(company, ("free_cash_flow_fy",))
    if ttm and fy and ttm.split(" (", 1)[0] != fy.split(" (", 1)[0]:
        return f"{ttm}; {fy}"
    return ttm or fy


def _detailed_company_summaries(state: dict[str, Any], since: int = 0) -> str:
    """One data-backed row per company the analysis covered (never unrelated holdings)."""
    holdings = set((state.get(st.PROVIDER_SYMBOLS) or {}).values())
    companies = _summary_companies(state, since)
    all_financial = bool(companies) and all(c.get("analysis_profile") == "financial" for c in companies)
    header = ["Company", "Revenue growth", "Margin / ROE"]
    if not all_financial:
        header.append("Free cash flow")
    header.append("Valuation")
    rows = [
        "## Detailed Company Summaries",
        "",
        "Companies shown are those analysed above. Amounts use each company's reporting currency (ISO code) and every "
        "figure names its period (TTM = trailing four quarters and FY = latest fiscal year cover different 12-month windows); "
        f"\"{NOT_AVAILABLE}\" means the data source did not provide the value (it is not zero).",
        "",
        "| " + " | ".join(header) + " |",
        "|" + "---|" * len(header),
    ]
    skipped: list[str] = []
    for company in companies:
        ticker = company["provider_symbol"]
        name = company.get("company_name")
        label = f"{ticker} ({name})" if name and name != ticker else ticker
        if ticker not in holdings:
            label += " (comparison company)"
        financial = company.get("analysis_profile") == "financial"
        cells = [
            _metric_display(company, SUMMARY_METRICS[0][1]),
            _metric_display(company, ("roe_ttm", "roe_fy") if financial else SUMMARY_METRICS[1][1]),
        ]
        if not all_financial:
            cells.append("not applicable (bank)" if financial else _fcf_summary_cell(company))
        cells.append(_metric_display(company, ("price_to_tangible_book", "price_to_book") if financial else SUMMARY_METRICS[3][1]))
        if all(cell is None for cell in cells):
            skipped.append(label)
            continue
        values = [label, *(NOT_AVAILABLE if cell is None else cell for cell in cells)]
        rows.append("| " + " | ".join(value.replace("|", r"\|") for value in values) + " |")
    if skipped:
        rows += ["", f"No figures could be retrieved for: {', '.join(skipped)}."]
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


class PortfolioChat:
    def __init__(
        self,
        *,
        model: Any = None,
        fast_model: Any = None,
        data: MarketDataService | None = None,
        enable_timing: bool | None = None,
        tool_workers: int = 4,
    ) -> None:
        if model is None:
            from .llm import create_lehmus_fast_model, create_lehmus_model

            model = create_lehmus_model()
            if fast_model is None:
                fast_model = create_lehmus_fast_model()
        enabled = timing_enabled_from_env() if enable_timing is None else enable_timing
        self._timing = TimingCollector(enabled=enabled)
        self._tool_workers = max(1, tool_workers)
        self.data = data or MarketDataService()
        self.data.set_timing(self._timing)
        self._trace = TraceRecorder(timing=self._timing)
        self._sessions = InMemorySessionService()
        self._runner = Runner(
            agent=create_portfolio_manager(model, self.data, fast_model=fast_model),
            app_name=APP_NAME,
            session_service=self._sessions,
            plugins=[self._trace],
        )
        self._session_id: str | None = None

    @property
    def timing_enabled(self) -> bool:
        return self._timing.enabled

    @timing_enabled.setter
    def timing_enabled(self, value: bool) -> None:
        self._timing.enabled = bool(value)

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
        summaries_before = len(before.get(st.SUMMARY_LOG) or [])
        self._timing.begin_turn()
        self.data.begin_research_turn()
        run_config = RunConfig(
            tool_thread_pool_config=ToolThreadPoolConfig(max_workers=self._tool_workers)
        )
        text = ""
        try:
            async for event in self._runner.run_async(
                user_id=USER_ID,
                session_id=self._session_id,
                new_message=types.Content(role="user", parts=[types.Part(text=message)]),
                run_config=run_config,
            ):
                if event.is_final_response() and event.content and event.author == "portfolio_manager":
                    text = "".join(p.text or "" for p in event.content.parts or [] if not p.thought)
            state = await self.state()
            unverified = st.unverified_links(text, state) if text else []
            sources = st.research_section(text, state, researched_before)
            if sources:
                text = f"{text}\n\n{sources}" if text else sources
            calls = self._trace.calls[first_call:]
            if len(state.get(st.SUMMARY_LOG) or []) > summaries_before:
                text = _replace_detailed_company_summaries(
                    text, _detailed_company_summaries(state, summaries_before)
                )
        finally:
            turn_timing = self._timing.end_turn()
        return TurnResult(text=text, calls=calls, unverified_links=unverified, timing=turn_timing)
