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
from .data.service import MarketDataService
from .data.portfolio import load_portfolio_csv
from .data.symbols import load_symbol_map, resolve_yahoo_symbols
from .tools import state as st

APP_NAME = "portfolio_analyzer"
USER_ID = "portfolio_user"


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

    @property
    def agents_consulted(self) -> list[str]:
        """Specialists the manager delegated to, in call order."""
        names = {"financial_analyst", "news_analyst", "risk_analyst", "full_portfolio_analysis"}
        return [c.tool for c in self.calls if c.agent == "portfolio_manager" and c.tool in names]


class PortfolioChat:
    def __init__(self, *, model: Any = None, data: MarketDataService | None = None) -> None:
        if model is None:
            from .llm import create_lehmus_model

            model = create_lehmus_model()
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
        researched_before = len((await self.state()).get(st.RESEARCH_LOG) or [])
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
        return TurnResult(text=text, calls=self._trace.calls[first_call:], unverified_links=unverified)
