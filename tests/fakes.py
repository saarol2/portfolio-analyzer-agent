"""Offline test doubles: synthetic market data and a scripted LLM."""

from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from types import MappingProxyType

import numpy as np
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_response import LlmResponse
from google.genai import types

from portfolio_analyzer.data_service import MarketDataService
from portfolio_analyzer.fundamentals import (
    CompanyFundamentals,
    FundamentalMetric,
    FundamentalsUnavailable,
)
from portfolio_analyzer.market_data import (
    FXRateBar,
    FXRateHistory,
    PriceBar,
    PriceHistory,
)
from portfolio_analyzer.news import CompanyNews, NewsArticle, NewsUnavailable

NOW = datetime(2026, 1, 15, tzinfo=timezone.utc)
CSV = (
    "Symbol,Exchange,Quantity,AverageCostPerShare,Currency\n"
    "AAA,NASDAQ,10,100.00,USD\n"
    "BBB,SFB,50,200.00,SEK\n"
    "CCC,HEL,100,5.00,EUR\n"
)
SECTORS = {"AAA": "Technology", "BBB.ST": "Industrials", "CCC.HE": "Consumer", "PEER": "Technology"}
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

    def get_company_fundamentals(self, symbol):
        self.calls.append(symbol)
        if symbol not in SECTORS:
            raise FundamentalsUnavailable(f"No data for {symbol}.")
        pe = FundamentalMetric(
            "trailing_pe", Decimal(10 + len(symbol)), "ratio", None,
            "trailing_12_months", None, "trailingPE",
        )
        return CompanyFundamentals(
            provider_symbol=symbol, company_name=f"{symbol} Inc", sector=SECTORS[symbol],
            industry="Industry", quote_currency="USD", financial_currency="USD",
            metrics=MappingProxyType({"trailing_pe": pe}), source="fake", fetched_at=NOW,
            business_summary="Makes things.",
        )


class FakeNews:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.calls: list[str] = []

    def get_company_news(self, symbol):
        self.calls.append(symbol)
        if self.fail:
            raise NewsUnavailable("news feed down")
        article = NewsArticle("a1", symbol, f"{symbol} announces results", "Summary", "Wire", NOW, None)
        return CompanyNews(symbol, (article,), "fake", NOW, 30)


def make_data(*, news_fails: bool = False, **kwargs) -> tuple[MarketDataService, FakePrices, FakeFundamentals, FakeNews]:
    prices, fundamentals, news = FakePrices(), FakeFundamentals(), FakeNews(news_fails)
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
        step = self._plan(role, text.lower())
        if done < len(step):
            name, args = step[done]
            part = types.Part.from_function_call(name=name, args=args)
            yield LlmResponse(content=types.Content(role="model", parts=[part]))
            return
        responses = self._function_responses(llm_request.contents)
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
    def _plan(role: str, text: str) -> list[tuple[str, dict]]:
        request = {"request": text}
        if role == "Portfolio Manager":
            if "halve" in text:
                change = {"symbol": "AAA", "action": "change_percent", "value": "-50"}
                return [("create_scenario", {"description": "Halve AAA", "changes": [change]}),
                        ("risk_analyst", {"request": "compare scenario s1 with the real portfolio"})]
            if "refresh" in text:
                return [("refresh_market_data", {}), ("risk_analyst", request)]
            if "comprehensive" in text or "analyze" in text:
                return [("full_portfolio_analysis", request)]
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
            if "competitor" in text or "compare" in text:
                return [("compare_companies", {"subject": "AAA", "peers": ["PEER", "BAD"]})]
            return [("get_company_fundamentals", {"symbols": []})]
        if role == "News Analyst":
            return [("get_company_news", {"symbols": []})]
        return []
