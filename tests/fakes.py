"""Offline test doubles: synthetic market data and a scripted LLM."""

from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from types import MappingProxyType

import numpy as np
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_response import LlmResponse
from pydantic import PrivateAttr
from google.genai import types

from portfolio_analyzer.data.service import MarketDataService
from portfolio_analyzer.data.fundamentals import (
    CompanyFundamentals,
    FundamentalMetric,
    FundamentalsUnavailable,
)
from portfolio_analyzer.data.market_data import (
    FXRateBar,
    FXRateHistory,
    PriceBar,
    PriceHistory,
)
from portfolio_analyzer.data.financial_statements import CompanyStatements, StatementsUnavailable
from portfolio_analyzer.data.research import Page, SearchHit
from portfolio_analyzer.data.news import CompanyNews, NewsArticle, NewsUnavailable

NOW = datetime(2026, 1, 15, tzinfo=timezone.utc)
CSV = (
    "Symbol,Exchange,Quantity,AverageCostPerShare,Currency\n"
    "AAA,NASDAQ,10,100.00,USD\n"
    "BBB,SFB,50,200.00,SEK\n"
    "CCC,HEL,100,5.00,EUR\n"
)
SECTORS = {
    "AAA": "Technology", "BBB.ST": "Industrials", "CCC.HE": "Consumer", "PEER": "Technology",
    "SAMEIND": "Technology", "OILCO": "Energy", "RIVAL.ST": "Industrials",
}
INDUSTRIES = {
    "AAA": "Software", "BBB.ST": "Machinery", "CCC.HE": "Apparel", "PEER": "Software",
    "SAMEIND": "Semiconductors", "OILCO": "Oil & Gas", "RIVAL.ST": "Machinery",
}
DAYS = [date(2025, 6, 1) + timedelta(days=i) for i in range(120)]


def _series(seed: int, start: float, vol: float) -> list[float]:
    rng = np.random.default_rng(seed)
    return list(start * np.exp(np.cumsum(rng.normal(0.0003, vol, len(DAYS)))))


class FakePrices:
    def __init__(self) -> None:
        self.calls: list[str] = []
        self._data = {
            "AAA": _series(1, 120, 0.02),
            "BBB.ST": _series(2, 210, 0.012),
            "CCC.HE": _series(3, 5.5, 0.015),
        }

    def get_price_history(self, symbol, *, period="1y", interval="1d"):
        self.calls.append(symbol)
        closes = self._data[symbol]
        bars = tuple(PriceBar(d, c, c) for d, c in zip(DAYS, closes))
        return PriceHistory(symbol, bars, "fake", NOW)

    def get_fx_rate_history(self, source, target, *, period="1y", interval="1d"):
        self.calls.append(f"{source}{target}")
        base = {"USD": 0.9, "SEK": 0.09}[source]
        closes = _series(4 if source == "USD" else 5, base, 0.003)
        bars = tuple(FXRateBar(d, c) for d, c in zip(DAYS, closes))
        return FXRateHistory(source, target, bars, "fake", NOW)


class FakeFundamentals:
    def __init__(self) -> None:
        self.calls: list[str] = []
        self.unavailable: set[str] = set()

    def get_company_fundamentals(self, symbol):
        self.calls.append(symbol)
        if symbol not in SECTORS or symbol in self.unavailable:
            raise FundamentalsUnavailable(f"No data for {symbol}.")
        pe = FundamentalMetric(
            "trailing_pe", Decimal(10 + len(symbol)), "ratio", None,
            "trailing_12_months", None, "trailingPE",
        )
        income = FundamentalMetric(
            "net_income_ttm", Decimal("1000"), "currency", "USD",
            "trailing_12_months", date(2025, 9, 30), "netIncomeToCommon",
        )
        return CompanyFundamentals(
            provider_symbol=symbol, company_name=f"{symbol} Inc", sector=SECTORS[symbol],
            industry=INDUSTRIES[symbol], quote_currency="USD", financial_currency="USD",
            metrics=MappingProxyType({"trailing_pe": pe, "net_income_ttm": income}), source="fake", fetched_at=NOW,
            business_summary="Makes things.", website=f"https://www.{symbol.split('.')[0].lower()}.com",
        )


QUARTER_ENDS = [date(2024, 12, 31), date(2025, 3, 31), date(2025, 6, 30), date(2025, 9, 30)]
QUARTER_ENDS_PRIOR = [date(2023, 12, 31), date(2024, 3, 31), date(2024, 6, 30), date(2024, 9, 30)]


class FakeStatements:
    """Synthetic statements: revenue 400/yr growing 10%, 25% operating margin."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.unavailable: set[str] = set()

    def get_company_statements(self, symbol):
        self.calls.append(symbol)
        if symbol not in SECTORS or symbol in self.unavailable:
            raise StatementsUnavailable(f"No statements for {symbol}.")
        quarters = QUARTER_ENDS_PRIOR + QUARTER_ENDS
        quarterly = {
            "Total Revenue": {d: 100.0 + 2 * i for i, d in enumerate(quarters)},
            "Operating Income": {d: 25.0 for d in quarters},
            "Net Income": {d: 20.0 for d in quarters},
            "Operating Cash Flow": {d: 30.0 for d in quarters},
            "Capital Expenditure": {d: -10.0 for d in quarters},
            "Total Debt": {d: 100.0 for d in quarters},
            "Cash And Cash Equivalents": {d: 60.0 for d in quarters},
            "Stockholders Equity": {d: 200.0 for d in quarters},
        }
        annual = {
            "Total Revenue": {date(2024, 12, 31): 400.0, date(2023, 12, 31): 364.0},
            "Operating Income": {date(2024, 12, 31): 100.0, date(2023, 12, 31): 90.0},
            "Net Income": {date(2024, 12, 31): 80.0, date(2023, 12, 31): 72.0},
            "Operating Cash Flow": {date(2024, 12, 31): 120.0},
            "Capital Expenditure": {date(2024, 12, 31): -40.0},
            "Stockholders Equity": {date(2024, 12, 31): 200.0, date(2023, 12, 31): 180.0},
        }
        return CompanyStatements(symbol, annual, quarterly, "fake", NOW)


class FakeResearch:
    """Scripted search/fetch so research tests never touch the network."""

    def __init__(self, hits=(), pages=None, search_error=None) -> None:
        self.hits = list(hits)
        self.pages = pages or {}
        self.search_error = search_error
        self.queries: list[str] = []

    def search(self, query, *, max_results=8):
        self.queries.append(query)
        if self.search_error:
            raise self.search_error
        return self.hits

    def fetch(self, url):
        if url not in self.pages:
            from portfolio_analyzer.data.research import ResearchError
            raise ResearchError(f"cannot fetch {url}")
        return self.pages[url]


class FakeNews:
    def __init__(self, fail: bool = False, sparse: bool = False) -> None:
        self.fail = fail
        self.sparse = sparse
        self.calls: list[str] = []

    def get_company_news(self, symbol):
        self.calls.append(symbol)
        if self.fail:
            raise NewsUnavailable("news feed down")
        full = NewsArticle(
            "a1", symbol, f"{symbol} announces results", "Summary", "Wire", NOW,
            f"https://news.example/{symbol}/a1",
        )
        sparse = NewsArticle("a2", symbol, "Untitled rumour", None, None, None, None)
        return CompanyNews(symbol, (full, sparse) if self.sparse else (full,), "fake", NOW, 30)


def make_data(
    *, news_fails: bool = False, sparse_news: bool = False, **kwargs
) -> tuple[MarketDataService, FakePrices, FakeFundamentals, FakeNews]:
    prices, fundamentals, news = FakePrices(), FakeFundamentals(), FakeNews(news_fails, sparse_news)
    kwargs.setdefault("statements_provider", FakeStatements())
    kwargs.setdefault("research_client", FakeResearch())
    kwargs.setdefault("sleep", lambda _s: None)
    service = MarketDataService(
        price_provider=prices, fx_provider=prices,
        fundamentals_provider=fundamentals, news_provider=news, **kwargs,
    )
    return service, prices, fundamentals, news


class ScriptedLlm(BaseLlm):
    """A stand-in for the real model that routes like a sensible LLM would.

    It picks the role from the agent's system instruction and decides which
    tool(s) to call from the wording of the request. After tool results arrive
    it answers with text. Because the real ADK agent tree runs around it, tests
    exercise genuine AgentTool delegation, ParallelAgent fan-out and state.
    """

    model: str = "scripted"
    fail_roles: tuple[str, ...] = ()
    _tool_results: list = PrivateAttr(default_factory=list)

    @property
    def tool_results(self) -> list[tuple[str, dict]]:
        """(tool name, result) pairs as the model saw them, in order."""
        return self._tool_results

    async def generate_content_async(self, llm_request, stream=False):
        system = str(llm_request.config.system_instruction)
        role = next(
            (r for r in ("Portfolio Manager", "Financial Analyst", "News Analyst", "Risk Analyst")
             if f"You are the {r}" in system),
            "unknown",
        )
        if role in self.fail_roles:
            raise RuntimeError(f"{role} model unavailable")
        text, done = self._last_user_text_and_progress(llm_request.contents)
        step = self._plan(role, text.lower(), system)
        if done < len(step):
            name, args = step[done]
            part = types.Part.from_function_call(name=name, args=args)
            yield LlmResponse(content=types.Content(role="model", parts=[part]))
            return
        responses = self._function_responses(llm_request.contents)
        self._tool_results.extend(r for r in responses if r not in self._tool_results)
        summary = "; ".join(f"{n}:{(r or {}).get('status', 'ok')}" for n, r in responses[-4:])
        yield LlmResponse(
            content=types.Content(role="model", parts=[types.Part(text=f"{role} answer [{summary}]")])
        )

    @staticmethod
    def _last_user_text_and_progress(contents):
        last_text, last_index = "", -1
        for i, content in enumerate(contents):
            texts = [p.text for p in content.parts or [] if p.text]
            if content.role == "user" and texts:
                last_text, last_index = " ".join(texts), i
        done = sum(
            1 for c in contents[last_index + 1:] for p in c.parts or [] if p.function_response
        )
        return last_text, done

    @staticmethod
    def _function_responses(contents):
        return [
            (p.function_response.name, p.function_response.response)
            for c in contents for p in c.parts or [] if p.function_response
        ]

    @staticmethod
    def _plan(role: str, text: str, system_text: str = "") -> list[tuple[str, dict]]:
        request = {"request": text}
        if role == "Portfolio Manager":
            if "in-depth" in text or "in depth" in text:
                return [("financial_analyst", request)]
            if "best" in text:
                return [("financial_analyst", request)]
            if "halve" in text:
                change = {"symbol": "AAA", "action": "change_percent", "value": "-50"}
                return [("create_scenario", {"description": "Halve AAA", "changes": [change]}),
                        ("risk_analyst", {"request": "compare scenario s1 with the real portfolio"})]
            if "total value" in text or "portfolio value" in text:
                return [("get_portfolio_valuation", {})]
            if "refresh" in text:
                return [("refresh_market_data", {}), ("risk_analyst", request)]
            if "comprehensive" in text or "analyze" in text:
                return [("full_portfolio_analysis", request)]
            if "explain" in text or "why" in text:
                return [("financial_analyst", request)]
            if "competitor" in text or "compare" in text:
                return [("financial_analyst", request)]
            if "news" in text:
                return [("news_analyst", request)]
            if "volatil" in text or "risk" in text:
                return [("risk_analyst", request)]
            return []
        if role == "Risk Analyst":
            if "scenario s1" in text:
                return [("compare_scenario_risk", {"scenario_id": "s1"})]
            return [("get_portfolio_risk", {"scenario_id": ""})]
        if role == "Financial Analyst":
            if "producing one section of a concise" in system_text:
                return [("get_financial_analysis", {"symbols": [], "detail": "summary"})]
            if "in-depth" in text or "in depth" in text:
                return [("get_financial_analysis", {"symbols": ["AAA"], "detail": "detailed"})]
            if "best" in text:
                return [("get_financial_analysis", {"symbols": [], "detail": "summary"})]
            if "explain" in text or "why" in text:
                return [("research_financial_development", {
                    "symbol": "AAA", "topic": "capital expenditures", "candidate_causes": ["data centers"]})]
            if "competitor" in text or "compare" in text:
                peers = [{"ticker": "PEER", "name": "PEER Inc", "relationship": "direct", "rationale": "Same software products."}]
                return [("compare_companies", {"subject": "AAA", "peers": peers})]
            return [("get_financial_analysis", {"symbols": [], "detail": "summary"})]
        if role == "News Analyst":
            return [("get_company_news", {"symbols": []})]
        return []
