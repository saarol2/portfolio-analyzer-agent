"""Tests for /analyze concurrency, single-flight caching, empty news, prompts, payloads, and timing."""

import asyncio
import io
import tempfile
import threading
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import yfinance

from portfolio_analyzer.agents import create_portfolio_manager, financial, manager, news, risk
from portfolio_analyzer.app import PortfolioChat
from portfolio_analyzer.data.financial_statements import YahooFinanceStatementsProvider
from portfolio_analyzer.data.news import NewsUnavailable, YahooFinanceNewsProvider
from portfolio_analyzer.data.portfolio import parse_portfolio_csv
from portfolio_analyzer.data.service import MarketDataService
from portfolio_analyzer.data.snapshot import build_analysis_snapshot
from portfolio_analyzer.data.symbols import resolve_yahoo_symbols
from portfolio_analyzer.tools.financial_tools import make_financial_tools
from portfolio_analyzer.tools.news_tools import make_news_tools
from portfolio_analyzer.tools.risk_tools import make_risk_tools

from fakes import CSV, FakeFundamentals, FakeNews, FakePrices, FakeStatements, NOW, ScriptedLlm, make_data
from test_tools import context, tool


class ConcurrentSpecialistToolsTests(unittest.IsolatedAsyncioTestCase):
    async def test_parallel_analyze_runs_specialist_tools_concurrently(self) -> None:
        """All three synchronous specialist tools overlap via RunConfig.tool_thread_pool_config."""
        delay = 0.15
        active = 0
        max_active = 0
        lock = threading.Lock()
        loop_thread = threading.get_ident()
        tool_threads: set[int] = set()

        def track_sleep() -> None:
            nonlocal active, max_active
            with lock:
                tool_threads.add(threading.get_ident())
                active += 1
                max_active = max(max_active, active)
            try:
                time.sleep(delay)
            finally:
                with lock:
                    active -= 1

        data, prices, fundamentals, news_provider = make_data()
        orig_news = news_provider.get_company_news
        orig_price = prices.get_price_history
        orig_stmts = data._statements_provider.get_company_statements

        news_once = threading.Event()
        price_once = threading.Event()
        stmt_once = threading.Event()

        def slow_news(symbol: str):
            if not news_once.is_set():
                news_once.set()
                track_sleep()
            return orig_news(symbol)

        def slow_price(symbol: str, **kwargs):
            if not price_once.is_set():
                price_once.set()
                track_sleep()
            return orig_price(symbol, **kwargs)

        def slow_stmts(symbol: str):
            if not stmt_once.is_set():
                stmt_once.set()
                track_sleep()
            return orig_stmts(symbol)

        news_provider.get_company_news = slow_news
        prices.get_price_history = slow_price
        data._statements_provider.get_company_statements = slow_stmts

        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "p.csv"
            csv_path.write_text(CSV, encoding="utf-8")
            chat = PortfolioChat(model=ScriptedLlm(), data=data, enable_timing=True)
            await chat.start(csv_path)
            result = await chat.ask("Please analyze my portfolio")

        self.assertGreaterEqual(max_active, 2, "Expected specialist tools to overlap concurrently")
        self.assertNotIn(loop_thread, tool_threads, "Sync tools must not block the asyncio loop thread")
        self.assertIsNotNone(result.timing)
        phases = result.timing.phases()
        # Sum of specialist tool durations must exceed their union wall-clock span when overlapping
        self.assertGreater(phases["specialist_tools_sum_s"], phases["specialist_tools_wall_s"])


class ThreadSafeSingleFlightCacheTests(unittest.TestCase):
    def test_concurrent_same_key_requests_fetch_once(self) -> None:
        barrier = threading.Barrier(4)
        calls = 0
        calls_lock = threading.Lock()
        fundamentals = FakeFundamentals()
        orig = fundamentals.get_company_fundamentals

        def slow_get(symbol: str):
            nonlocal calls
            with calls_lock:
                calls += 1
            time.sleep(0.08)
            return orig(symbol)

        fundamentals.get_company_fundamentals = slow_get
        service = MarketDataService(
            price_provider=FakePrices(),
            fx_provider=FakePrices(),
            fundamentals_provider=fundamentals,
            news_provider=FakeNews(),
            statements_provider=FakeStatements(),
            sleep=lambda _: None,
        )
        results = []
        errors = []

        def worker():
            try:
                barrier.wait(timeout=2)
                results.append(service.get_fundamentals("c1", "AAA"))
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5)

        self.assertEqual(errors, [])
        self.assertEqual(len(results), 4)
        self.assertEqual(calls, 1, "Single-flight lock must deduplicate simultaneous same-key fetches")
        self.assertEqual(sum(1 for r in results if not r.from_cache), 1)
        self.assertEqual(sum(1 for r in results if r.from_cache), 3)

    def test_concurrent_different_keys_do_not_block_each_other(self) -> None:
        active = 0
        max_active = 0
        lock = threading.Lock()
        fundamentals = FakeFundamentals()
        orig = fundamentals.get_company_fundamentals

        def slow_get(symbol: str):
            nonlocal active, max_active
            with lock:
                active += 1
                max_active = max(max_active, active)
            try:
                time.sleep(0.08)
                return orig(symbol)
            finally:
                with lock:
                    active -= 1

        fundamentals.get_company_fundamentals = slow_get
        service = MarketDataService(
            price_provider=FakePrices(),
            fx_provider=FakePrices(),
            fundamentals_provider=fundamentals,
            news_provider=FakeNews(),
            statements_provider=FakeStatements(),
            sleep=lambda _: None,
        )
        threads = [
            threading.Thread(target=service.get_fundamentals, args=("c1", sym))
            for sym in ("AAA", "BBB.ST", "CCC.HE")
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5)

        self.assertGreaterEqual(max_active, 2)


class EmptyNewsNoRetryTests(unittest.TestCase):
    def test_empty_and_stale_news_do_not_retry_or_sleep(self) -> None:
        sleeps: list[float] = []
        calls = {"n": 0}
        now = datetime(2026, 1, 15, 12, 0, tzinfo=timezone.utc)

        class QuietTicker:
            def __init__(self, items):
                self._items = items

            @property
            def news(self):
                calls["n"] += 1
                return self._items

        for label, payload in (
            ("empty", []),
            ("stale", [{"id": "old", "content": {"title": "Old", "pubDate": "2025-01-01T00:00:00Z"}}]),
        ):
            with self.subTest(label):
                calls["n"] = 0
                sleeps.clear()
                provider = YahooFinanceNewsProvider(
                    lambda _: QuietTicker(payload),
                    clock=lambda: now,
                )
                service = MarketDataService(
                    price_provider=FakePrices(),
                    fx_provider=FakePrices(),
                    fundamentals_provider=FakeFundamentals(),
                    news_provider=provider,
                    statements_provider=FakeStatements(),
                    retries=2,
                    retry_delay_seconds=1.0,
                    sleep=sleeps.append,
                )
                res = service.get_news("c1", "MEKKO.HE")
                self.assertEqual(res.value.articles, ())
                self.assertEqual(calls["n"], 1)
                self.assertEqual(sleeps, [])
                # Subsequent call hits cache without touching provider again
                cached = service.get_news("c1", "MEKKO.HE")
                self.assertTrue(cached.from_cache)
                self.assertEqual(calls["n"], 1)

    def test_transient_network_error_is_still_retried(self) -> None:
        sleeps: list[float] = []
        calls = {"n": 0}
        now = datetime(2026, 1, 15, 12, 0, tzinfo=timezone.utc)

        class FlakyTicker:
            @property
            def news(self):
                calls["n"] += 1
                if calls["n"] == 1:
                    raise TimeoutError("timed out")
                return [{"id": "a1", "content": {"title": "Recovered", "pubDate": "2026-01-14T12:00:00Z"}}]

        provider = YahooFinanceNewsProvider(lambda _: FlakyTicker(), clock=lambda: now)
        service = MarketDataService(
            price_provider=FakePrices(),
            fx_provider=FakePrices(),
            fundamentals_provider=FakeFundamentals(),
            news_provider=provider,
            statements_provider=FakeStatements(),
            retries=1,
            retry_delay_seconds=0.5,
            sleep=sleeps.append,
        )
        res = service.get_news("c1", "ATCO-B.ST")
        self.assertEqual(len(res.value.articles), 1)
        self.assertEqual(calls["n"], 2)
        self.assertEqual(sleeps, [0.5])


class OverviewInstructionsAndPromptTests(unittest.TestCase):
    def test_overview_news_analyst_has_no_research_or_search_instructions(self) -> None:
        self.assertNotIn("call research_company_development", news.OVERVIEW_INSTRUCTION)
        self.assertNotIn("call search_company_news", news.OVERVIEW_INSTRUCTION)
        self.assertIn("get_company_news", news.OVERVIEW_INSTRUCTION)
        self.assertIn("Neither search_company_news nor research_company_development is available", news.OVERVIEW_INSTRUCTION)
        overview_agent = news.create_news_analyst(ScriptedLlm(), make_data()[0], overview=True)
        self.assertEqual({t.__name__ for t in overview_agent.tools}, {"get_company_news"})
        # Full in-depth news analyst keeps research_company_development
        full_agent = news.create_news_analyst(ScriptedLlm(), make_data()[0], overview=False)
        self.assertEqual(
            {t.__name__ for t in full_agent.tools},
            {"get_company_news", "search_company_news", "research_company_development"},
        )
        self.assertIn("research_company_development", news.INSTRUCTION)
        self.assertIn("do NOT call research_company_development", news.INSTRUCTION)

    def test_overview_risk_analyst_drops_scenario_tool_and_instructions(self) -> None:
        overview_agent = risk.create_risk_analyst(ScriptedLlm(), make_data()[0], overview=True)
        self.assertEqual({t.__name__ for t in overview_agent.tools}, {"get_portfolio_risk"})
        self.assertNotIn("compare_scenario_risk", risk.OVERVIEW_INSTRUCTION)
        full_agent = risk.create_risk_analyst(ScriptedLlm(), make_data()[0], overview=False)
        self.assertEqual({t.__name__ for t in full_agent.tools}, {"get_portfolio_risk", "compare_scenario_risk"})
        self.assertIn("compare_scenario_risk", risk.INSTRUCTION)

    def test_overview_prompts_are_much_shorter_than_in_depth_prompts(self) -> None:
        self.assertLess(len(financial.OVERVIEW_INSTRUCTION), len(financial.INSTRUCTION) * 0.35)
        self.assertLess(len(news.OVERVIEW_INSTRUCTION), len(news.INSTRUCTION) * 0.6)
        self.assertLess(len(risk.OVERVIEW_INSTRUCTION), len(risk.INSTRUCTION) * 0.7)


class ConcurrentYahooFetchTests(unittest.TestCase):
    def test_statements_provider_fetches_six_tables_concurrently(self) -> None:
        active = 0
        max_active = 0
        lock = threading.Lock()
        df = pd.DataFrame(
            {pd.Timestamp("2025-12-31"): [100.0]},
            index=["Total Revenue"],
        )

        class SlowStatementsTicker:
            def _load(self):
                nonlocal active, max_active
                with lock:
                    active += 1
                    max_active = max(max_active, active)
                try:
                    time.sleep(0.05)
                    return df
                finally:
                    with lock:
                        active -= 1

            income_stmt = property(_load)
            cashflow = property(_load)
            balance_sheet = property(_load)
            quarterly_income_stmt = property(_load)
            quarterly_cashflow = property(_load)
            quarterly_balance_sheet = property(_load)

        factory = Mock(return_value=SlowStatementsTicker())
        provider = YahooFinanceStatementsProvider(factory, max_workers=3)
        result = provider.get_company_statements("AAA")

        factory.assert_called_once_with("AAA")
        self.assertGreaterEqual(max_active, 2)
        self.assertLessEqual(max_active, 3)
        self.assertIn("Total Revenue", result.annual)
        self.assertIn("Total Revenue", result.quarterly)

    def test_snapshot_fetches_prices_and_fx_concurrently(self) -> None:
        portfolio = parse_portfolio_csv(io.StringIO(CSV))
        symbols = resolve_yahoo_symbols(portfolio)
        active = 0
        max_active = 0
        lock = threading.Lock()
        prices = FakePrices()
        orig_p = prices.get_price_history
        orig_fx = prices.get_fx_rate_history

        def slow_p(sym, **kw):
            nonlocal active, max_active
            with lock:
                active += 1
                max_active = max(max_active, active)
            try:
                time.sleep(0.05)
                return orig_p(sym, **kw)
            finally:
                with lock:
                    active -= 1

        def slow_fx(src, dst, **kw):
            nonlocal active, max_active
            with lock:
                active += 1
                max_active = max(max_active, active)
            try:
                time.sleep(0.05)
                return orig_fx(src, dst, **kw)
            finally:
                with lock:
                    active -= 1

        prices.get_price_history = slow_p
        prices.get_fx_rate_history = slow_fx
        snap = build_analysis_snapshot(
            portfolio,
            base_currency="EUR",
            provider_symbols=symbols,
            price_provider=prices,
            fx_provider=prices,
        )
        self.assertGreaterEqual(max_active, 2)
        self.assertEqual(snap.issues, ())
        self.assertEqual(len(snap.price_histories), 3)
        self.assertEqual(set(snap.fx_histories), {"USD", "SEK"})


class PayloadAndTimingTests(unittest.IsolatedAsyncioTestCase):
    def test_summary_financial_payload_is_compact_while_detailed_keeps_research_fields(self) -> None:
        data, *_ = make_data()
        ctx = context()
        fin_tool = tool(make_financial_tools(data), "get_financial_analysis")
        summary = fin_tool([], "summary", ctx)
        detailed = fin_tool([], "detailed", ctx)

        # Summary omits redundant raw floats and null notes, deduplicates data_retrieval per symbol
        self.assertEqual(len(summary["data_retrieval"]), 3)
        for company in summary["companies"]:
            for figs in company["figures"].values():
                for f in figs:
                    self.assertNotIn("value", f)
                    if "note" in f:
                        self.assertIsNotNone(f["note"])
            for dev in company["notable_developments"]:
                self.assertEqual(set(dev), {"code", "summary"})

        # Detailed retains raw values, history_table, profit_bridge, cash_flow_context
        for company in detailed["companies"]:
            for figs in company["figures"].values():
                for f in figs:
                    self.assertIn("value", f)
            self.assertIn("history_table", company)
            self.assertIn("profit_bridge", company)

    def test_risk_payload_omits_assumed_price_change_without_scenario_shocks(self) -> None:
        data, *_ = make_data()
        ctx = context()
        result = tool(make_risk_tools(data), "get_portfolio_risk")("", ctx)
        for holding in result["report"]["holdings"]:
            self.assertNotIn("assumed_price_change_percent", holding)

    async def test_timing_instrumentation_is_toggleable_and_tracks_cold_vs_warm_cache(self) -> None:
        data, *_ = make_data()
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "p.csv"
            csv_path.write_text(CSV, encoding="utf-8")

            # Disabled by default
            chat_off = PortfolioChat(model=ScriptedLlm(), data=data, enable_timing=False)
            await chat_off.start(csv_path)
            off_res = await chat_off.ask("Please analyze my portfolio")
            self.assertIsNone(off_res.timing)

            # Enabled: cold run then warm run
            chat_on = PortfolioChat(model=ScriptedLlm(), data=make_data()[0], enable_timing=True)
            await chat_on.start(csv_path)
            cold = await chat_on.ask("Please analyze my portfolio")
            warm = await chat_on.ask("Please analyze my portfolio")

        self.assertIsNotNone(cold.timing)
        self.assertIsNotNone(warm.timing)
        self.assertGreater(cold.timing.total_s, 0.0)
        self.assertGreaterEqual(len(cold.timing.model_calls), 8)
        self.assertGreaterEqual(len(cold.timing.tool_calls), 4)
        cold_y = cold.timing.yahoo_summary()
        warm_y = warm.timing.yahoo_summary()
        self.assertGreater(cold_y["fresh_requests"], 0)
        self.assertEqual(warm_y["fresh_requests"], 0)
        self.assertGreater(warm_y["cache_hits"], 0)
        self.assertIn("[timing]", cold.timing.format_report())


class ModelRoutingTests(unittest.TestCase):
    def test_fast_model_is_assigned_to_news_risk_and_overview_specialists(self) -> None:
        from google.adk.tools import AgentTool
        from portfolio_analyzer.agents import create_portfolio_manager

        main_model = ScriptedLlm()
        fast_model = ScriptedLlm()
        mgr = create_portfolio_manager(main_model, make_data()[0], fast_model=fast_model)

        self.assertIs(mgr.model, main_model)
        agent_tools = {t.agent.name: t.agent for t in mgr.tools if isinstance(t, AgentTool)}
        self.assertIs(agent_tools["financial_analyst"].model, main_model)
        self.assertIs(agent_tools["news_analyst"].model, fast_model)
        self.assertIs(agent_tools["risk_analyst"].model, fast_model)

        parallel = agent_tools["full_portfolio_analysis"].sub_agents[0]
        overview_agents = {a.name: a for a in parallel.sub_agents}
        self.assertIs(overview_agents["financial_analyst"].model, fast_model)
        self.assertIs(overview_agents["news_analyst"].model, fast_model)
        self.assertIs(overview_agents["risk_analyst"].model, fast_model)

    def test_create_lehmus_fast_model_reads_env_and_requires_setting(self) -> None:
        import os
        from unittest import mock
        from portfolio_analyzer import llm

        with mock.patch.object(llm, "load_dotenv"), mock.patch.dict(
            os.environ,
            {
                "LEHMUS_API_KEY": "k",
                "LEHMUS_BASE_URL": "https://lehmus.example/v1",
                "LEHMUS_MODEL": "main-model",
                "LEHMUS_FAST_MODEL": "fast-model",
            },
            clear=True,
        ):
            fast = llm.create_lehmus_fast_model()
            self.assertEqual(fast.model, "openai/fast-model")

        with mock.patch.object(llm, "load_dotenv"), mock.patch.dict(
            os.environ,
            {
                "LEHMUS_API_KEY": "k",
                "LEHMUS_BASE_URL": "https://lehmus.example/v1",
                "LEHMUS_MODEL": "main-model",
            },
            clear=True,
        ):
            with self.assertRaisesRegex(RuntimeError, "Missing LEHMUS_FAST_MODEL"):
                llm.create_lehmus_fast_model()


if __name__ == "__main__":
    unittest.main()
