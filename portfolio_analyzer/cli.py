"""Command-line entry point for portfolio analysis."""

import argparse
import asyncio
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Sequence

from google.adk.agents import Agent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.workflow._errors import DynamicNodeFailError
from google.genai import types
from litellm.exceptions import Timeout as LiteLLMTimeout
from pydantic import ValidationError

from .analysis_service import AnalysisDataUnavailable, analyze_portfolio
from .analytics import PortfolioAnalyticsError, PortfolioRisk
from .financial_analyst import (
    FinancialAnalysis,
    FinancialAnalysisDraft,
    FinancialAnalysisValidationError,
    create_financial_analyst_agent,
    enrich_financial_analysis,
)
from .fundamentals import (
    CompanyFundamentals,
    FundamentalsError,
    FundamentalsProvider,
    YahooFinanceFundamentalsProvider,
)
from .market_data import (
    MarketDataError,
    YahooFinanceProvider,
)
from .news import CompanyNews, YahooFinanceNewsProvider
from .news_analyst import (
    NewsAnalysis,
    NewsAnalysisDraft,
    NewsAnalysisValidationError,
    create_news_analyst_agent,
    enrich_news_analysis,
)
from .portfolio import Portfolio, PortfolioCsvError, load_portfolio_csv
from .peer_discovery import (
    PeerDiscoveryDraft,
    PeerDiscoveryValidationError,
    PeerSuggestionDraft,
    create_peer_discovery_agent,
    validate_peer_suggestions,
)
from .report import render_portfolio_report
from .risk_analyst import (
    RiskAnalysis,
    RiskAnalysisDraft,
    RiskAnalysisValidationError,
    create_risk_analyst_agent,
    enrich_risk_analysis,
)
from .snapshot import SnapshotInputError, HoldingKey

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_NAME = "portfolio_analyzer"
USER_ID = "portfolio_user"


class AgentRequestTimeout(RuntimeError):
    """Raised when a Lehmus request exceeds its configured timeout."""


class AgentResponseError(RuntimeError):
    """Raised when an agent response cannot be safely used."""


class SymbolMapError(ValueError):
    """Raised when a Yahoo symbol override file is malformed."""


class YahooSymbolResolutionError(ValueError):
    """Raised when a holding cannot be mapped to a Yahoo Finance symbol."""


_EXCHANGE_ALIASES_TO_MIC = {
    "NASDAQ": "XNAS",
    "NYSE": "XNYS",
    "SFB": "XSTO",
    "STO": "XSTO",
    "CPH": "XCSE",
    "HEL": "XHEL",
    "XHEL": "XHEL",
    "HELSINKI": "XHEL",
}
_FALLBACK_MIC_TO_YAHOO_SUFFIX = {
    "XNAS": "",
    "XNYS": "",
    "XSTO": "ST",
    "XCSE": "CO",
    "XHEL": "HE",
}


def _yahoo_mic_suffixes() -> Mapping[str, str]:
    """Use yfinance's MIC mapping when available, with a legacy-safe fallback."""
    try:
        from yfinance import const
    except ImportError:
        return _FALLBACK_MIC_TO_YAHOO_SUFFIX

    mapping = getattr(const, "_MIC_TO_YAHOO_SUFFIX", None)
    if not isinstance(mapping, Mapping):
        return _FALLBACK_MIC_TO_YAHOO_SUFFIX
    return {
        mic.upper(): suffix
        for mic, suffix in mapping.items()
        if isinstance(mic, str) and isinstance(suffix, str)
    }


def load_symbol_map(path: str | Path) -> dict[HoldingKey, str]:
    """Load explicit Yahoo ticker overrides keyed by `SYMBOL|EXCHANGE`."""
    try:
        raw_mapping = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise SymbolMapError(f"Invalid JSON in symbol map {path}: {error}.") from error
    except UnicodeDecodeError as error:
        raise SymbolMapError(f"Symbol map {path} must be UTF-8 encoded.") from error

    if not isinstance(raw_mapping, dict):
        raise SymbolMapError("The symbol map must be a JSON object.")

    result: dict[HoldingKey, str] = {}
    for raw_key, provider_symbol in raw_mapping.items():
        if not isinstance(raw_key, str) or not isinstance(provider_symbol, str):
            raise SymbolMapError("Symbol-map keys and values must all be strings.")
        parts = raw_key.split("|")
        if len(parts) != 2 or not all(part.strip() for part in parts):
            raise SymbolMapError(
                f"Invalid symbol-map key {raw_key!r}; expected SYMBOL|EXCHANGE."
            )
        key = (parts[0].strip().upper(), parts[1].strip().upper())
        if key in result:
            raise SymbolMapError(f"Duplicate symbol-map entry for {raw_key!r}.")
        if not provider_symbol.strip():
            raise SymbolMapError(f"Yahoo symbol for {raw_key!r} must not be empty.")
        result[key] = provider_symbol.strip()
    return result


def resolve_yahoo_symbols(
    portfolio: Portfolio,
    overrides: dict[HoldingKey, str] | None = None,
) -> dict[HoldingKey, str]:
    """Resolve portfolio tickers from supported exchange suffixes and overrides."""
    holdings = portfolio.holdings
    override_map = overrides or {}
    holding_keys = {
        (holding.symbol, holding.exchange)
        for holding in holdings
    }
    unused_overrides = sorted(set(override_map) - holding_keys)
    if unused_overrides:
        raise YahooSymbolResolutionError(
            "Yahoo symbol overrides do not match portfolio holdings: "
            + ", ".join(
                f"{symbol}/{exchange}" for symbol, exchange in unused_overrides
            )
            + "."
        )

    resolved: dict[HoldingKey, str] = {}
    mic_suffixes = _yahoo_mic_suffixes()
    known_suffixes = {suffix.upper() for suffix in mic_suffixes.values() if suffix}
    for holding in holdings:
        key = (holding.symbol, holding.exchange)
        override = override_map.get(key)
        if override is not None:
            resolved[key] = override
            continue

        exchange = holding.exchange.upper()
        mic = _EXCHANGE_ALIASES_TO_MIC.get(exchange, exchange)
        suffix = mic_suffixes.get(mic)
        if suffix is None:
            raise YahooSymbolResolutionError(
                f"Unsupported exchange {holding.exchange!r} for "
                f"{holding.symbol}; add an override with --symbol-map."
            )
        symbol = holding.symbol
        existing_suffix = symbol.rpartition(".")[2].upper()
        if existing_suffix not in known_suffixes and suffix:
            symbol += f".{suffix}"
        resolved[key] = symbol

    return resolved


async def _run_agent_with_tool(
    agent: Agent,
    *,
    tool_name: str,
    prompt: str,
) -> str:
    session_service = InMemorySessionService()
    session = await session_service.create_session(
        app_name=APP_NAME,
        user_id=USER_ID,
    )
    runner = Runner(
        agent=agent,
        app_name=APP_NAME,
        session_service=session_service,
    )
    message = types.Content(
        role="user",
        parts=[types.Part(text=prompt)],
    )

    final_text: str | None = None
    tool_calls = 0
    try:
        async for event in runner.run_async(
            user_id=USER_ID,
            session_id=session.id,
            new_message=message,
        ):
            tool_calls += sum(
                call.name == tool_name for call in event.get_function_calls()
            )
            if not event.is_final_response() or event.content is None:
                continue
            text = "".join(
                part.text
                for part in event.content.parts or []
                if part.text is not None
            )
            if text:
                final_text = text
    except DynamicNodeFailError as error:
        if isinstance(error.error, LiteLLMTimeout):
            raise AgentRequestTimeout(
                f"The {agent.name} Lehmus request timed out; no AI "
                "interpretation was produced."
            ) from None
        raise

    if tool_calls != 1:
        raise AgentResponseError(
            f"{agent.name} must call {tool_name} exactly once; "
            f"observed {tool_calls} calls."
        )
    if final_text is None:
        raise AgentResponseError(
            f"The {agent.name} completed without a text response."
        )
    return final_text


async def _run_risk_analyst(risk: PortfolioRisk) -> RiskAnalysis:
    agent = create_risk_analyst_agent(risk)
    final_text = await _run_agent_with_tool(
        agent,
        tool_name="get_portfolio_risk_metrics",
        prompt=(
            "Interpret the prepared portfolio risk metrics. Explain the main "
            "observations and their limitations in plain language."
        ),
    )
    try:
        draft = RiskAnalysisDraft.model_validate_json(final_text)
    except ValidationError as error:
        details = "; ".join(
            f"{'.'.join(str(part) for part in item['loc'])}: {item['msg']}"
            for item in error.errors()
        )
        raise AgentResponseError(
            f"The Risk Analyst response format was invalid: {details}"
        ) from None
    try:
        return enrich_risk_analysis(draft, risk)
    except RiskAnalysisValidationError as error:
        raise AgentResponseError(
            "The Risk Analyst referenced metrics that are unavailable in this run."
        ) from None


async def _run_financial_analyst(
    fundamentals: Sequence[CompanyFundamentals],
    *,
    peer_fundamentals: Sequence[CompanyFundamentals] = (),
    peer_suggestions: Sequence[PeerSuggestionDraft] = (),
) -> FinancialAnalysis:
    agent = create_financial_analyst_agent(
        fundamentals,
        peer_fundamentals=peer_fundamentals,
        peer_suggestions=peer_suggestions,
    )
    final_text = await _run_agent_with_tool(
        agent,
        tool_name="get_fundamentals_for_all_holdings",
        prompt=(
            "Interpret the prepared company fundamentals. Explain the most "
            "important metric findings and their limitations in plain language. "
            "Review the AI-suggested candidates against their retrieved "
            "profiles, select only relevant candidates, and interpret the "
            "supplied peer comparisons without calculating additional values."
        ),
    )
    try:
        draft = FinancialAnalysisDraft.model_validate_json(final_text)
    except ValidationError as error:
        details = "; ".join(
            f"{'.'.join(str(part) for part in item['loc'])}: {item['msg']}"
            for item in error.errors()
        )
        raise AgentResponseError(
            f"The Financial Analyst response format was invalid: {details}"
        ) from None
    try:
        return enrich_financial_analysis(
            draft,
            fundamentals,
            peer_fundamentals=peer_fundamentals,
            peer_suggestions=peer_suggestions,
        )
    except FinancialAnalysisValidationError as error:
        raise AgentResponseError(
            "The Financial Analyst response did not match the available "
            f"company data: {error}"
        ) from None


async def _run_peer_discovery_agent(
    fundamentals: Sequence[CompanyFundamentals],
) -> tuple[tuple[PeerSuggestionDraft, ...], tuple[str, ...]]:
    agent = create_peer_discovery_agent(fundamentals)
    final_text = await _run_agent_with_tool(
        agent,
        tool_name="get_portfolio_company_profiles",
        prompt=(
            "Review the retrieved portfolio company profiles and suggest a "
            "small shortlist of plausible publicly traded competitors. Return "
            "Yahoo Finance symbols and business-overlap rationales."
        ),
    )
    try:
        draft = PeerDiscoveryDraft.model_validate_json(final_text)
    except ValidationError as error:
        details = "; ".join(
            f"{'.'.join(str(part) for part in item['loc'])}: {item['msg']}"
            for item in error.errors()
        )
        raise AgentResponseError(
            f"The Peer Discovery response format was invalid: {details}"
        ) from None
    try:
        suggestions, warnings = validate_peer_suggestions(draft, fundamentals)
    except PeerDiscoveryValidationError as error:
        raise AgentResponseError(
            f"The Peer Discovery response was invalid: {error}"
        ) from None
    return suggestions, warnings


def _fetch_discovered_peer_fundamentals(
    suggestions: Sequence[PeerSuggestionDraft],
    holdings: Sequence[CompanyFundamentals],
    provider: FundamentalsProvider,
) -> tuple[tuple[CompanyFundamentals, ...], tuple[str, ...]]:
    holdings_by_symbol = {
        company.provider_symbol.casefold(): company
        for company in holdings
    }
    fetched_by_symbol: dict[str, CompanyFundamentals] = {}
    warnings: list[str] = []
    for symbol in dict.fromkeys(
        suggestion.peer_provider_symbol for suggestion in suggestions
    ):
        if symbol.casefold() in holdings_by_symbol:
            continue
        try:
            company = provider.get_company_fundamentals(symbol)
        except FundamentalsError as error:
            warnings.append(
                f"Could not retrieve suggested peer {symbol}: {error}"
            )
            continue
        if company.provider_symbol.casefold() != symbol.casefold():
            warnings.append(
                f"Yahoo Finance returned {company.provider_symbol!r} for "
                f"suggested peer {symbol!r}; the candidate was ignored."
            )
            continue
        if not company.company_name:
            warnings.append(
                f"Yahoo Finance did not provide a company name for suggested "
                f"peer {symbol}; the candidate was ignored."
            )
            continue
        fetched_by_symbol[symbol] = company

    return tuple(fetched_by_symbol.values()), tuple(warnings)


async def _run_news_analyst(news_batch: Sequence[CompanyNews]) -> NewsAnalysis:
    agent = create_news_analyst_agent(news_batch)
    final_text = await _run_agent_with_tool(
        agent,
        tool_name="get_recent_news_for_all_holdings",
        prompt=(
            "First call get_recent_news_for_all_holdings exactly once. Then "
            "review the retrieved company news, filter out irrelevant articles, "
            "summarize material developments, distinguish reported information "
            "from speculation, and explain possible implications cautiously."
        ),
    )
    try:
        draft = NewsAnalysisDraft.model_validate_json(final_text)
    except ValidationError as error:
        details = "; ".join(
            f"{'.'.join(str(part) for part in item['loc'])}: {item['msg']}"
            for item in error.errors()
        )
        raise AgentResponseError(
            f"The News Analyst response format was invalid: {details}"
        ) from None
    try:
        return enrich_news_analysis(draft, news_batch)
    except NewsAnalysisValidationError as error:
        raise AgentResponseError(
            f"The News Analyst response did not match retrieved articles: {error}"
        ) from None


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Fetch shared portfolio data, calculate deterministic analytics, "
            "and render a consolidated report with analyst interpretations."
        )
    )
    parser.add_argument(
        "portfolio",
        nargs="?",
        default=str(PROJECT_ROOT / "mock_positions.csv"),
        help="Portfolio CSV path (default: mock_positions.csv).",
    )
    parser.add_argument(
        "--symbol-map",
        help=(
            "Optional JSON file overriding Yahoo tickers, keyed by "
            "SYMBOL|EXCHANGE."
        ),
    )
    parser.add_argument(
        "--base-currency",
        default="EUR",
        help="Portfolio reporting currency (default: EUR).",
    )
    parser.add_argument(
        "--period",
        default="1y",
        help="Yahoo Finance history period (default: 1y).",
    )
    parser.add_argument(
        "--interval",
        default="1d",
        help="Yahoo Finance history interval (default: 1d).",
    )
    args = parser.parse_args(argv)

    try:
        portfolio = load_portfolio_csv(args.portfolio)
        symbol_overrides = (
            load_symbol_map(args.symbol_map) if args.symbol_map else None
        )
        provider_symbols = resolve_yahoo_symbols(portfolio, symbol_overrides)
        provider = YahooFinanceProvider()
        fundamentals_provider = YahooFinanceFundamentalsProvider()
        news_provider = YahooFinanceNewsProvider()
        result = analyze_portfolio(
            portfolio,
            base_currency=args.base_currency,
            provider_symbols=provider_symbols,
            price_provider=provider,
            fx_provider=provider,
            fundamentals_provider=fundamentals_provider,
            news_provider=news_provider,
            period=args.period,
            interval=args.interval,
        )
    except (
        AnalysisDataUnavailable,
        MarketDataError,
        PortfolioAnalyticsError,
        PortfolioCsvError,
        SnapshotInputError,
        SymbolMapError,
        YahooSymbolResolutionError,
        OSError,
    ) as error:
        parser.error(str(error))

    fundamentals_by_symbol = {
        company.provider_symbol: company
        for company in result.snapshot.fundamentals.values()
    }
    analysis_errors: list[str] = []
    analysis_warnings: list[str] = []
    financial_analysis: FinancialAnalysis | None = None
    peer_suggestions: tuple[PeerSuggestionDraft, ...] = ()
    peer_fundamentals: tuple[CompanyFundamentals, ...] = ()
    if fundamentals_by_symbol:
        try:
            peer_suggestions, discovery_warnings = asyncio.run(
                _run_peer_discovery_agent(
                    tuple(fundamentals_by_symbol.values())
                )
            )
            analysis_warnings.extend(discovery_warnings)
            peer_fundamentals, retrieval_warnings = (
                _fetch_discovered_peer_fundamentals(
                    peer_suggestions,
                    tuple(fundamentals_by_symbol.values()),
                    fundamentals_provider,
                )
            )
            analysis_warnings.extend(retrieval_warnings)
        except (AgentRequestTimeout, AgentResponseError) as error:
            analysis_errors.append(f"Peer Discovery failed: {error}")
        try:
            financial_analysis = asyncio.run(
                _run_financial_analyst(
                    tuple(fundamentals_by_symbol.values()),
                    peer_fundamentals=peer_fundamentals,
                    peer_suggestions=peer_suggestions,
                )
            )
        except (AgentRequestTimeout, AgentResponseError) as error:
            analysis_errors.append(f"Financial Analyst failed: {error}")

    news_by_symbol = {
        company.provider_symbol: company
        for company in result.snapshot.news.values()
    }
    news_analysis: NewsAnalysis | None = None
    if news_by_symbol:
        try:
            news_analysis = asyncio.run(
                _run_news_analyst(tuple(news_by_symbol.values()))
            )
        except (AgentRequestTimeout, AgentResponseError) as error:
            analysis_errors.append(f"News Analyst failed: {error}")

    risk_analysis: RiskAnalysis | None = None
    try:
        risk_analysis = asyncio.run(_run_risk_analyst(result.risk))
    except (AgentRequestTimeout, AgentResponseError) as error:
        analysis_errors.append(f"Risk Analyst failed: {error}")
    print(
        render_portfolio_report(
            result,
            financial_analysis=financial_analysis,
            news_analysis=news_analysis,
            risk_analysis=risk_analysis,
            peer_suggestions=peer_suggestions,
            peer_fundamentals=peer_fundamentals,
            analysis_errors=analysis_errors,
            analysis_warnings=analysis_warnings,
        )
    )
    return 1 if analysis_errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
