"""Behavioural tests of the real ADK agent tree driven by a scripted LLM."""

import tempfile
import unittest
from pathlib import Path

from google.adk.agents import ParallelAgent, SequentialAgent
from google.adk.tools import AgentTool

from portfolio_analyzer.agents import create_portfolio_manager
from portfolio_analyzer.data.market_data import MarketDataUnavailable
from portfolio_analyzer.app import PortfolioChat
from portfolio_analyzer.tools import state as st

from fakes import CSV, ScriptedLlm, make_data

SPECIALISTS = {"financial_analyst", "news_analyst", "risk_analyst"}


def tool_names(agent) -> set[str]:
    return {t.name if hasattr(t, "name") else t.__name__ for t in agent.tools}


class AgentTreeTests(unittest.TestCase):
    def setUp(self) -> None:
        data, *_ = make_data()
        self.manager = create_portfolio_manager(ScriptedLlm(), data)

    def agent_tools(self):
        return {t.agent.name: t.agent for t in self.manager.tools if isinstance(t, AgentTool)}

    def test_manager_delegates_through_agent_tools(self) -> None:
        agents = self.agent_tools()
        self.assertEqual(set(agents), SPECIALISTS | {"full_portfolio_analysis"})

    def test_full_analysis_runs_specialists_in_parallel_then_gathers(self) -> None:
        pipeline = self.agent_tools()["full_portfolio_analysis"]
        self.assertIsInstance(pipeline, SequentialAgent)
        parallel, collector = pipeline.sub_agents
        self.assertIsInstance(parallel, ParallelAgent)
        self.assertEqual({a.name for a in parallel.sub_agents}, SPECIALISTS)
        self.assertEqual(collector.name, "findings_collector")

    def test_each_specialist_only_has_its_own_tools(self) -> None:
        agents = self.agent_tools()
        self.assertEqual(tool_names(agents["financial_analyst"]), {"get_financial_analysis", "compare_companies", "research_financial_development"})
        self.assertEqual(tool_names(agents["news_analyst"]), {"get_company_news", "search_company_news", "research_company_development"})
        self.assertEqual(tool_names(agents["risk_analyst"]), {"get_portfolio_risk", "compare_scenario_risk"})

    def test_manager_instruction_separates_general_questions_from_portfolio_ones(self) -> None:
        from portfolio_analyzer.agents.manager import INSTRUCTION

        self.assertIn("WITHOUT calling any tool", INSTRUCTION)
        self.assertIn("MUST be a tool call", INSTRUCTION)

    def test_manager_has_no_analysis_tools_of_its_own(self) -> None:
        own = {t.__name__ for t in self.manager.tools if not isinstance(t, AgentTool)}
        self.assertEqual(own, {
            "get_portfolio_valuation",
            "get_portfolio_overview",
            "create_scenario",
            "refresh_market_data",
        })


class ConversationTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.dir = tempfile.TemporaryDirectory()
        self.csv = Path(self.dir.name) / "p.csv"
        self.csv.write_text(CSV, encoding="utf-8")

    def tearDown(self) -> None:
        self.dir.cleanup()

    async def chat(self, *, llm=None, **data_kwargs):
        data, prices, fundamentals, news = make_data(**data_kwargs)
        chat = PortfolioChat(model=llm or ScriptedLlm(), data=data)
        await chat.start(self.csv)
        chat.providers = (prices, fundamentals, news)
        return chat

    @staticmethod
    def pairs(result):
        return [(c.agent, c.tool) for c in result.calls]

    async def test_volatility_question_goes_to_risk_analyst_only(self) -> None:
        chat = await self.chat()
        result = await chat.ask("What is the volatility of AAA?")

        self.assertEqual(result.agents_consulted, ["risk_analyst"])
        self.assertIn(("risk_analyst", "get_portfolio_risk"), self.pairs(result))
        self.assertFalse({"financial_analyst", "news_analyst"} & {a for a, _ in self.pairs(result)})
        self.assertIn("risk_analyst:ok", result.text)

    async def test_total_value_question_uses_direct_valuation_tool(self) -> None:
        chat = await self.chat()

        result = await chat.ask("What is the total value of my portfolio?")

        self.assertEqual(
            self.pairs(result),
            [("portfolio_manager", "get_portfolio_valuation")],
        )
        self.assertEqual(result.agents_consulted, [])
        self.assertIn("get_portfolio_valuation:ok", result.text)

    async def test_competitor_question_goes_to_financial_analyst_only(self) -> None:
        chat = await self.chat()
        result = await chat.ask("Who are the competitors of AAA?")

        self.assertEqual(result.agents_consulted, ["financial_analyst"])
        self.assertIn(("financial_analyst", "compare_companies"), self.pairs(result))
        self.assertNotIn("risk_analyst", {a for a, _ in self.pairs(result)})

    async def test_news_question_goes_to_news_analyst_only(self) -> None:
        chat = await self.chat()
        result = await chat.ask("Any recent news on my holdings?")

        self.assertEqual(result.agents_consulted, ["news_analyst"])
        self.assertIn(("news_analyst", "get_company_news"), self.pairs(result))

    async def test_comprehensive_analysis_consults_all_three_specialists(self) -> None:
        chat = await self.chat()
        result = await chat.ask("Please analyze my portfolio")

        self.assertEqual(result.agents_consulted, ["full_portfolio_analysis"])
        used = set(self.pairs(result))
        self.assertTrue({
            ("financial_analyst", "get_financial_analysis"),
            ("news_analyst", "get_company_news"),
            ("risk_analyst", "get_portfolio_risk"),
        } <= used)
        state = await chat.state()
        for key in (st.FINANCIAL_FINDINGS, st.NEWS_FINDINGS, st.RISK_FINDINGS):
            self.assertIn("answer", state[key])

    async def test_analyze_never_researches_but_why_and_explain_questions_do(self) -> None:
        for prompt in ("Please analyze my portfolio", "Run a comprehensive analysis of my whole portfolio"):
            result = await (await self.chat()).ask(prompt)
            self.assertNotIn("research_financial_development", {t for _, t in self.pairs(result)})
        for prompt in ("Why did AAA's capital expenditure rise?", "Explain AAA's capital expenditure"):
            result = await (await self.chat()).ask(prompt)
            self.assertIn(("financial_analyst", "research_financial_development"), self.pairs(result))

    def test_the_overview_analyst_has_no_research_or_peer_tools(self) -> None:
        from portfolio_analyzer.agents.pipeline import create_full_analysis
        parallel = create_full_analysis(ScriptedLlm(), make_data()[0]).sub_agents[0]
        financial = next(a for a in parallel.sub_agents if a.name == "financial_analyst")
        self.assertEqual(tool_names(financial), {"get_financial_analysis"})

    def test_overview_pipeline_uses_overview_instructions_without_altering_standalone_specialists(self) -> None:
        from google.adk.agents.readonly_context import ReadonlyContext
        from portfolio_analyzer.agents import create_portfolio_manager
        from portfolio_analyzer.agents.manager import INSTRUCTION as MANAGER_INSTRUCTION
        from portfolio_analyzer.cli import ANALYZE_PROMPT

        data, *_ = make_data()
        manager = create_portfolio_manager(ScriptedLlm(), data)
        agent_tools = {t.agent.name: t.agent for t in manager.tools if isinstance(t, AgentTool)}
        parallel = agent_tools["full_portfolio_analysis"].sub_agents[0]
        overview = {a.name: a for a in parallel.sub_agents}

        class FakeCtx(ReadonlyContext):
            def __init__(self):
                pass
            @property
            def state(self):
                return {}

        ctx = FakeCtx()
        fin_overview = overview["financial_analyst"].instruction(ctx)
        fin_full = agent_tools["financial_analyst"].instruction(ctx)
        news_overview = overview["news_analyst"].instruction(ctx)
        news_full = agent_tools["news_analyst"].instruction(ctx)
        risk_overview = overview["risk_analyst"].instruction(ctx)
        risk_full = agent_tools["risk_analyst"].instruction(ctx)

        self.assertIn("1-2 concise, interpretive sentences", fin_overview)
        self.assertIn("3-4 most significant", fin_overview)
        self.assertNotIn("1-2 concise, interpretive sentences", fin_full)
        self.assertIn("Overview mode:", news_overview)
        self.assertIn("price-target", news_overview)
        self.assertNotIn("Overview mode:", news_full)
        self.assertIn("Overview mode:", risk_overview)
        self.assertIn("Most relevant correlations", risk_overview)
        self.assertNotIn("Overview mode:", risk_full)
        self.assertIn("500-600 words", " ".join(MANAGER_INSTRUCTION.split()))
        self.assertIn("500-600 words", ANALYZE_PROMPT)
        self.assertIn("price targets", MANAGER_INSTRUCTION)

    async def test_general_concept_question_is_answered_without_delegation(self) -> None:
        chat = await self.chat()
        prices, fundamentals, news = chat.providers
        baseline = len(prices.calls)

        result = await chat.ask("What is the difference between P/E and P/B?")

        self.assertEqual(result.calls, [])
        self.assertTrue(result.text)
        self.assertEqual((len(prices.calls), fundamentals.calls, news.calls), (baseline, [], []))

    async def test_news_metadata_reaches_the_analysts_model_without_fabrication(self) -> None:
        llm = ScriptedLlm()
        chat = await self.chat(llm=llm, sparse_news=True)

        await chat.ask("Any recent news on my holdings?")

        result = next(r for name, r in llm.tool_results if name == "get_company_news")
        articles = result["companies"][0]["articles"]
        self.assertEqual(
            articles[0]["citation"],
            "[AAA announces results](https://news.example/AAA/a1) — Wire, 2026-01-15",
        )
        self.assertEqual(articles[1]["missing_metadata"], ["publisher", "published_at", "url"])
        self.assertIsNone(articles[1]["url"])
        self.assertIn("retrieved_at", result["data_retrieval"][0])

    async def test_competitor_assessment_reaches_the_financial_analyst(self) -> None:
        llm = ScriptedLlm()
        chat = await self.chat(llm=llm)

        await chat.ask("Who are the competitors of AAA?")

        result = next(r for name, r in llm.tool_results if name == "compare_companies")
        self.assertEqual(result["peer_assessments"][0]["assessed_relationship"], "direct_competitor_candidate")
        self.assertEqual(result["data_retrieval"][0]["retrieval"], "fresh")

    async def test_detailed_analysis_calls_get_financial_analysis_with_detailed_mode(self) -> None:
        class DetailedAnalysisLlm(ScriptedLlm):
            @staticmethod
            def _plan(role: str, text: str, system_text: str = ""):
                if role == "Portfolio Manager" and "in-depth" in text:
                    return [("financial_analyst", {"request": text})]
                if role == "Financial Analyst":
                    return [(
                        "get_financial_analysis",
                        {"symbols": [], "detail": "detailed"},
                    )]
                return ScriptedLlm._plan(role, text, system_text)

        chat = await self.chat(llm=DetailedAnalysisLlm())
        result = await chat.ask("Give me an in-depth analysis of my holdings.")

        self.assertIn(
            ("financial_analyst", "get_financial_analysis"), self.pairs(result)
        )
        self.assertTrue(result.text)

    async def test_missing_price_history_fails_only_the_risk_analysis(self) -> None:
        chat = await self.chat()
        prices = chat.providers[0]
        original = prices.get_price_history

        def failing(symbol, **kwargs):
            if symbol == "AAA":
                raise MarketDataUnavailable("no prices for AAA")
            return original(symbol, **kwargs)

        prices.get_price_history = failing
        result = await chat.ask("analyze my portfolio")

        state = await chat.state()
        self.assertIn("get_portfolio_risk:error", state[st.RISK_FINDINGS])
        self.assertIn("get_financial_analysis:ok", state[st.FINANCIAL_FINDINGS])
        self.assertIn("get_company_news:ok", state[st.NEWS_FINDINGS])
        self.assertTrue(result.text)

    async def test_failed_news_retrieval_does_not_block_other_specialists(self) -> None:
        chat = await self.chat(news_fails=True)
        result = await chat.ask("analyze my portfolio")

        state = await chat.state()
        self.assertIn("get_portfolio_risk:ok", state[st.RISK_FINDINGS])
        self.assertIn("get_financial_analysis:ok", state[st.FINANCIAL_FINDINGS])
        self.assertIn("get_company_news:error", state[st.NEWS_FINDINGS])
        self.assertTrue(result.text)

    async def test_failed_specialist_model_is_reported_while_others_complete(self) -> None:
        chat = await self.chat(llm=ScriptedLlm(fail_roles=("News Analyst",)))
        await chat.ask("analyze my portfolio")

        state = await chat.state()
        self.assertIn("could not complete", state[st.NEWS_FINDINGS])
        self.assertIn("get_portfolio_risk:ok", state[st.RISK_FINDINGS])
        self.assertIn("get_financial_analysis:ok", state[st.FINANCIAL_FINDINGS])

    async def test_context_and_cached_data_persist_across_turns(self) -> None:
        chat = await self.chat()
        prices = chat.providers[0]
        await chat.ask("What is the volatility of AAA?")
        price_calls = len(prices.calls)
        first_state = await chat.state()

        second = await chat.ask("And the overall risk of the portfolio?")

        state = await chat.state()
        self.assertEqual(state[st.PORTFOLIO], first_state[st.PORTFOLIO])
        self.assertEqual(state[st.CONVERSATION_ID], first_state[st.CONVERSATION_ID])
        self.assertEqual(len(prices.calls), price_calls, "follow-up must reuse cached prices")
        self.assertEqual(second.agents_consulted, ["risk_analyst"])

    async def test_scenario_is_stored_separately_from_the_real_portfolio(self) -> None:
        chat = await self.chat()
        before = (await chat.state())[st.PORTFOLIO]

        result = await chat.ask("What if I halve my AAA position?")

        state = await chat.state()
        self.assertEqual(self.pairs(result)[:2], [("portfolio_manager", "create_scenario"), ("portfolio_manager", "risk_analyst")])
        self.assertIn(("risk_analyst", "compare_scenario_risk"), self.pairs(result))
        self.assertEqual(state[st.PORTFOLIO], before)
        self.assertEqual(state[st.SCENARIOS]["s1"]["holdings"][0]["quantity"], "5")

    async def test_refresh_request_clears_cache_before_delegating(self) -> None:
        chat = await self.chat()
        prices = chat.providers[0]
        await chat.ask("risk please")
        calls = len(prices.calls)

        result = await chat.ask("refresh the data and check risk")

        self.assertEqual(self.pairs(result)[0], ("portfolio_manager", "refresh_market_data"))
        self.assertGreater(len(prices.calls), calls)

    async def test_new_conversation_does_not_reuse_previous_data(self) -> None:
        chat = await self.chat()
        prices = chat.providers[0]
        await chat.ask("What if I halve my AAA position?")
        old = await chat.state()
        calls = len(prices.calls)

        await chat.start(self.csv)
        new = await chat.state()
        await chat.ask("risk please")

        self.assertNotEqual(new[st.CONVERSATION_ID], old[st.CONVERSATION_ID])
        self.assertEqual(new[st.SCENARIOS], {})
        self.assertGreater(len(prices.calls), calls, "new conversation must refetch")

    async def test_ask_before_start_is_an_error(self) -> None:
        data, *_ = make_data()
        with self.assertRaises(RuntimeError):
            await PortfolioChat(model=ScriptedLlm(), data=data).ask("hi")

    async def test_duplicate_news_tool_calls_in_same_turn_are_short_circuited(self) -> None:
        class LoopingNewsLlm(ScriptedLlm):
            @staticmethod
            def _plan(role: str, text: str, system_text: str = ""):
                if role == "News Analyst":
                    return [
                        ("get_company_news", {"symbols": []}),
                        ("get_company_news", {"symbols": ["AAA"]}),
                        ("get_company_news", {"symbols": []}),
                    ]
                return ScriptedLlm._plan(role, text, system_text)

        llm = LoopingNewsLlm()
        chat = await self.chat(llm=llm)
        _, _, news = chat.providers

        await chat.ask("Any recent news on my holdings?")

        self.assertEqual(len(news.calls), 3)  # fetched once for AAA, BBB.ST, CCC.HE
        state = await chat.state()
        self.assertIn(
            "get_company_news:ok; get_company_news:already_retrieved; get_company_news:already_retrieved",
            state[st.NEWS_FINDINGS],
        )

        # Next turn resets the per-turn guard cleanly so the first call succeeds again.
        await chat.ask("Any recent news on my holdings?")
        state2 = await chat.state()
        self.assertIn("get_company_news:ok; get_company_news:already_retrieved", state2[st.NEWS_FINDINGS])


if __name__ == "__main__":
    unittest.main()


class SourcePassthroughTests(unittest.IsolatedAsyncioTestCase):
    setUp = ConversationTests.setUp
    tearDown = ConversationTests.tearDown
    chat = ConversationTests.chat
    pairs = staticmethod(ConversationTests.pairs)

    async def test_research_citations_reach_the_final_answer_even_if_the_model_omits_them(self) -> None:
        from datetime import date
        from portfolio_analyzer.data.research import Page, SearchHit
        from fakes import FakeResearch, NOW
        url = "https://www.aaa.com/investors/q3-earnings-release"
        page = Page(url, "AAA Q3 earnings", "Capital expenditures increased due to investments in data centers and technical infrastructure. " * 2, date(2025, 10, 29), NOW)
        chat = await self.chat(research_client=FakeResearch([SearchHit("Q3", url)], {url: page}))

        result = await chat.ask("Explain AAA's capital expenditure increase")

        self.assertIn(("financial_analyst", "research_financial_development"), self.pairs(result))
        self.assertIn("Evidence check", result.text)
        self.assertIn(f"]({url})", result.text)  # clickable, appended by code: the scripted answer has no links
        self.assertIn("aaa.com", result.text)
        self.assertIn("2025-10-29", result.text)
        self.assertEqual(result.unverified_links, [])

    async def test_no_evidence_is_stated_explicitly_not_papered_over(self) -> None:
        result = await (await self.chat()).ask("Explain AAA's capital expenditure increase")
        self.assertIn("no relevant source was found", result.text)
        self.assertIn("UNVERIFIED HYPOTHESIS", result.text)

    async def test_irrelevant_sources_are_not_appended_and_labels_are_ceilinged(self) -> None:
        from datetime import date
        from portfolio_analyzer.data.research import Page, SearchHit
        from fakes import FakeResearch, NOW
        good = "https://www.aaa.com/investors/q3-earnings-release"
        news = "https://news.example/aaa-strategy"
        client = FakeResearch(
            [SearchHit("Q3", good), SearchHit("Strategy", news)],
            {
                good: Page(good, "AAA Q3 earnings", "AAA capital expenditures increased due to investments in data centers. " * 3, date(2025, 10, 29), NOW),
                # about capital expenditures, but never mentions the candidate cause and is only news
                news: Page(news, "AAA strategy", "AAA capital expenditures are a topic analysts like to discuss at length. " * 3, None, NOW),
            })
        result = await (await self.chat(research_client=client)).ask("Why did AAA's capital expenditure rise?")

        self.assertIn(good, result.text)
        self.assertNotIn(news, result.text)  # retrieved, but supports no candidate cause
        self.assertIn("at most CONFIRMED: data centers", result.text)

    async def test_news_only_mention_is_capped_at_plausible_in_the_final_answer(self) -> None:
        from portfolio_analyzer.data.research import Page, SearchHit
        from fakes import FakeResearch, NOW
        news = "https://news.example/aaa-capex"
        page = Page(news, "AAA capex", "AAA said capital expenditures rose because of investments in data centers. " * 3, None, NOW)
        result = await (await self.chat(research_client=FakeResearch([SearchHit("n", news)], {news: page}))).ask("Why did AAA's capital expenditure rise?")
        self.assertIn("at most INTERPRETATION: data centers", result.text)
        self.assertNotIn("CONFIRMED", result.text.replace("UNCONFIRMED", ""))

    async def test_a_source_the_answer_already_links_is_not_repeated(self) -> None:
        from datetime import date
        from portfolio_analyzer.data.research import Page, SearchHit
        from portfolio_analyzer.tools import state as st
        from fakes import FakeResearch, NOW
        url = "https://www.aaa.com/investors/q3-earnings-release"
        page = Page(url, "AAA Q3", "AAA capital expenditures increased due to investments in data centers. " * 3, date(2025, 10, 29), NOW)
        chat = await self.chat(research_client=FakeResearch([SearchHit("Q3", url)], {url: page}))
        await chat.ask("Explain AAA's capital expenditure")
        state = await chat.state()
        section = st.research_section(f"AAA capex rose [AAA]({url}), 2025-10-29.", state, 0)
        self.assertIn("at most CONFIRMED: data centers", section)
        self.assertIn("2025-10-29", section)  # the citation (publisher, date) is always shown
        self.assertNotIn("Capital expenditures increased", section)  # no excerpt for an already-cited source

    async def test_a_turn_only_lists_its_own_sources(self) -> None:
        from datetime import date
        from portfolio_analyzer.data.research import Page, SearchHit
        from fakes import FakeResearch, NOW
        url = "https://www.aaa.com/investors/q3-earnings-release"
        page = Page(url, "AAA Q3 earnings", "Capital expenditures increased due to investments in data centers. " * 3, date(2025, 10, 29), NOW)
        chat = await self.chat(research_client=FakeResearch([SearchHit("Q3", url)], {url: page}))
        await chat.ask("Explain AAA's capital expenditure increase")
        second = await chat.ask("What is the volatility of AAA?")
        self.assertNotIn("Evidence check", second.text)

    async def test_news_citations_reach_the_final_answer_even_if_the_model_omits_them(self) -> None:
        chat = await self.chat()
        result = await chat.ask("Any recent news on my holdings?")

        self.assertIn("News sources", result.text)
        self.assertIn("https://news.example/AAA/a1", result.text)
        self.assertEqual(result.unverified_links, [])

        follow_up = await chat.ask("What is the volatility of AAA?")
        self.assertNotIn("News sources", follow_up.text)

    async def test_already_linked_news_sources_are_not_repeated(self) -> None:
        chat = await self.chat()
        await chat.ask("Any recent news on my holdings?")
        state = await chat.state()
        already_linked = (
            "Summary with [a1](https://news.example/AAA/a1), "
            "[b1](https://news.example/BBB.ST/a1), "
            "[c1](https://news.example/CCC.HE/a1)."
        )
        section = st.news_section(already_linked, state, 0)
        self.assertEqual(section, "")

    async def test_data_freshness_section_surfaces_lagging_or_omitted_statement_dates(self) -> None:
        from types import SimpleNamespace
        from portfolio_analyzer.app import TraceRecorder

        trace = TraceRecorder()
        trace.begin_turn()
        tool = SimpleNamespace(name="get_financial_analysis")
        ctx = SimpleNamespace(agent_name="financial_analyst", function_call_id="c1")
        await trace.after_tool_callback(
            tool=tool,
            tool_args={"symbols": ["NVDA"], "detail": "detailed"},
            tool_context=ctx,
            result={
                "companies": [
                    {
                        "provider_symbol": "NVDA",
                        "company_name": "NVIDIA Corporation",
                        "periods": {
                            "trailing_twelve_months_end": "2026-07-31",
                            "latest_fiscal_year_end": "2026-01-31",
                        },
                        "data_quality_flags": [
                            {
                                "severity": "warning",
                                "code": "statements_lag_latest_quarter",
                                "message": (
                                    "Yahoo Finance's quarterly statements end 2026-07-31, but Yahoo's headline "
                                    "summary indicates a newer quarter ending 2026-10-25 has been reported."
                                ),
                            }
                        ],
                    }
                ]
            },
        )
        note = trace.data_freshness_section("Nvidia is growing strongly with 63.7% TTM net margin.")
        self.assertIn("Data freshness", note)
        self.assertIn("2026-07-31", note)
        self.assertIn("2026-10-25", note)
        # If the reply already included both dates, no duplicate footer is added.
        self.assertEqual(trace.data_freshness_section("Statements end 2026-07-31; newer quarter 2026-10-25."), "")

        # Focused up-to-date company: surfaces statement date if omitted from text, silent if present.
        trace.begin_turn()
        await trace.after_tool_callback(
            tool=tool,
            tool_args={"symbols": ["JPM"], "detail": "detailed"},
            tool_context=ctx,
            result={
                "companies": [
                    {
                        "provider_symbol": "JPM",
                        "company_name": "JPMorgan Chase & Co.",
                        "periods": {
                            "trailing_twelve_months_end": "2026-09-30",
                            "latest_fiscal_year_end": "2025-12-31",
                        },
                        "data_quality_flags": [],
                    }
                ]
            },
        )
        self.assertIn("TTM through 2026-09-30", trace.data_freshness_section("JPM has strong ROE."))
        self.assertEqual(trace.data_freshness_section("JPM TTM ending 2026-09-30 has strong ROE."), "")

        # Missing quarter gap (ttm_unavailable): shows available quarters and FY end date.
        trace.begin_turn()
        await trace.after_tool_callback(
            tool=tool,
            tool_args={"symbols": ["AMZN"], "detail": "summary"},
            tool_context=ctx,
            result={
                "companies": [
                    {
                        "provider_symbol": "AMZN",
                        "company_name": "Amazon.com, Inc.",
                        "periods": {
                            "trailing_twelve_months_end": "None",
                            "latest_fiscal_year_end": "2025-12-31",
                        },
                        "data_quality_flags": [
                            {
                                "severity": "warning",
                                "code": "ttm_unavailable",
                                "message": (
                                    "Yahoo Finance does not provide four consecutive quarters "
                                    "(available: 2026-09-30, 2026-03-31, 2025-12-31); "
                                    "fiscal-year figures (ending 2025-12-31) are used instead."
                                ),
                            }
                        ],
                    }
                ]
            },
        )
        amzn_note = trace.data_freshness_section("AMZN FY FCF dropped to USD 7.7B.")
        self.assertIn("four consecutive quarters", amzn_note)
        self.assertIn("2025-12-31", amzn_note)
