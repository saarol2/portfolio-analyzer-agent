"""Conversation engine: builds the agent team and runs ADK sessions.

This module owns the ADK Runner and session service. It knows nothing about
the terminal; the CLI (or a test) only calls ``start`` and ``ask``.
"""

from dataclasses import dataclass, field
import json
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
_READ_ONLY_TOOLS = frozenset({
    "get_company_news",
    "search_company_news",
    "get_financial_analysis",
    "get_portfolio_risk",
    "compare_scenario_risk",
    "get_portfolio_valuation",
    "get_portfolio_overview",
})


@dataclass(frozen=True)
class ToolCall:
    """One tool invocation, attributed to the agent that made it."""

    agent: str
    tool: str
    args: dict[str, Any]


class TraceRecorder(BasePlugin):
    """Records every tool call, optionally tracks timings, and guards against duplicate tool-call loops."""

    def __init__(self, timing: TimingCollector | None = None) -> None:
        super().__init__(name="trace_recorder")
        self.calls: list[ToolCall] = []
        self._lock = threading.Lock()
        self._timing = timing
        self._seen_calls: set[tuple[str, str, str]] = set()
        self._all_holdings_fetched: set[tuple[str, str]] = set()
        self._financial_periods: dict[str, dict[str, Any]] = {}

    def begin_turn(self) -> None:
        with self._lock:
            self._seen_calls.clear()
            self._all_holdings_fetched.clear()
            self._financial_periods.clear()

    def data_freshness_section(self, text: str) -> str:
        """Surface statement cutoff dates and lag/staleness warnings if the reply omitted them."""
        with self._lock:
            entries = list(self._financial_periods.values())
        if not entries:
            return ""
        focused = len(entries) <= 3
        lines: list[str] = []
        for item in entries:
            symbol = item["symbol"]
            name = item["name"] or symbol
            ttm = item["ttm_end"]
            fy = item["fy_end"]
            lag_msg = item["lag_msg"]
            ttm_msg = item["ttm_msg"]
            stale_msg = item["stale_msg"]
            latest = ttm or fy
            if lag_msg:
                dates = [d for d in (latest, item["lag_mrq"]) if d]
                if not all(d in text for d in dates):
                    lines.append(f"- {name} ({symbol}): {lag_msg}")
            elif ttm_msg:
                if not (fy and fy in text and "four consecutive quarters" in text.lower()):
                    lines.append(f"- {name} ({symbol}): {ttm_msg}")
            elif stale_msg:
                if not latest or latest not in text:
                    lines.append(f"- {name} ({symbol}): {stale_msg}")
            elif focused and latest and latest not in text:
                parts = []
                if ttm:
                    parts.append(f"TTM through {ttm}")
                if fy:
                    parts.append(f"FY ending {fy}")
                lines.append(f"- {name} ({symbol}): statement data covers {', '.join(parts)}.")
        if not lines:
            return ""
        return "**Data freshness** (Yahoo Finance statements):\n" + "\n".join(lines)

    @staticmethod
    def _all_holdings_key(agent: str, tool_name: str, tool_args: dict[str, Any]) -> tuple[str, str] | None:
        if tool_name == "get_company_news":
            return (agent, tool_name)
        if tool_name == "get_financial_analysis":
            detail = str(tool_args.get("detail", "summary")).strip().lower()
            return (agent, f"{tool_name}:{detail}")
        return None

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
        if self._timing:
            self._timing.start_model(self._model_key(callback_context))
        return None

    async def after_model_callback(self, *, callback_context, llm_response):
        if self._timing and self._timing.enabled:
            parts = getattr(getattr(llm_response, "content", None), "parts", None) or []
            self._timing.finish_model(
                self._model_key(callback_context),
                getattr(callback_context, "agent_name", "agent"),
                output_chars=sum(len(p.text or "") for p in parts if not getattr(p, "thought", False)),
                thought_chars=sum(len(p.text or "") for p in parts if getattr(p, "thought", False)),
                tool_calls=tuple(p.function_call.name for p in parts if getattr(p, "function_call", None) and p.function_call.name),
            )
        return None

    async def on_model_error_callback(self, *, callback_context, llm_request, error):
        if self._timing:
            self._timing.finish_model(
                self._model_key(callback_context),
                getattr(callback_context, "agent_name", "agent"),
                error=type(error).__name__,
            )
        return None

    async def before_tool_callback(self, *, tool, tool_args, tool_context):
        agent = tool_context.agent_name
        args_copy = dict(tool_args)
        args_key = json.dumps(args_copy, sort_keys=True, default=str)
        duplicate = False
        with self._lock:
            self.calls.append(ToolCall(agent, tool.name, args_copy))
            if tool.name == "refresh_market_data":
                self._seen_calls.clear()
                self._all_holdings_fetched.clear()
            elif tool.name in _READ_ONLY_TOOLS:
                call_key = (agent, tool.name, args_key)
                all_key = self._all_holdings_key(agent, tool.name, args_copy)
                if call_key in self._seen_calls or (all_key is not None and all_key in self._all_holdings_fetched):
                    duplicate = True
                else:
                    self._seen_calls.add(call_key)
                    if all_key is not None and not args_copy.get("symbols"):
                        self._all_holdings_fetched.add(all_key)
        if duplicate:
            return {
                "status": "already_retrieved",
                "message": (
                    f"{tool.name} already returned this data earlier in the same turn. "
                    "Do NOT call it again; write your response now using the results already retrieved."
                ),
            }
        if self._timing:
            self._timing.start_tool(self._tool_key(tool, tool_context))
        return None

    async def after_tool_callback(self, *, tool, tool_args, tool_context, result):
        if tool.name == "get_financial_analysis" and isinstance(result, dict):
            companies = result.get("companies") or []
            if companies:
                with self._lock:
                    for company in companies:
                        if not isinstance(company, dict):
                            continue
                        symbol = str(company.get("provider_symbol") or "")
                        if not symbol:
                            continue
                        periods = company.get("periods") or {}
                        ttm_end = periods.get("trailing_twelve_months_end")
                        fy_end = periods.get("latest_fiscal_year_end")
                        ttm_str = None if not ttm_end or str(ttm_end) == "None" else str(ttm_end)
                        fy_str = None if not fy_end or str(fy_end) == "None" else str(fy_end)
                        flags = {
                            f.get("code"): f.get("message", "")
                            for f in (company.get("data_quality_flags") or [])
                            if isinstance(f, dict)
                        }
                        lag_msg = flags.get("statements_lag_latest_quarter", "")
                        lag_dates = [tok.rstrip(".") for tok in lag_msg.split() if len(tok.rstrip(".")) == 10 and tok[4:5] == "-"]
                        self._financial_periods[symbol] = {
                            "symbol": symbol,
                            "name": company.get("company_name"),
                            "ttm_end": ttm_str,
                            "fy_end": fy_str,
                            "lag_msg": lag_msg,
                            "lag_mrq": lag_dates[-1] if len(lag_dates) >= 2 else None,
                            "ttm_msg": flags.get("ttm_unavailable", ""),
                            "stale_msg": flags.get("stale_data", ""),
                        }
        if self._timing:
            self._timing.finish_tool(self._tool_key(tool, tool_context), tool_context.agent_name, tool.name)
        return None

    async def on_tool_error_callback(self, *, tool, tool_args, tool_context, error):
        if self._timing:
            self._timing.finish_tool(
                self._tool_key(tool, tool_context), tool_context.agent_name, tool.name, error=type(error).__name__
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
        news_before = len(before.get(st.NEWS_LOG) or [])
        researched_before = len(before.get(st.RESEARCH_LOG) or [])
        self._trace.begin_turn()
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
            freshness = self._trace.data_freshness_section(text)
            if freshness:
                text = f"{text}\n\n{freshness}" if text else freshness
            news_sources = st.news_section(text, state, news_before)
            if news_sources:
                text = f"{text}\n\n{news_sources}" if text else news_sources
            sources = st.research_section(text, state, researched_before)
            if sources:
                text = f"{text}\n\n{sources}" if text else sources
            calls = self._trace.calls[first_call:]
        finally:
            turn_timing = self._timing.end_turn()
        return TurnResult(text=text, calls=calls, unverified_links=unverified, timing=turn_timing)
