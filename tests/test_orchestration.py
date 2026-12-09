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
        self.assertEqual(tool_names(agents["financial_analyst"]), {"get_company_fundamentals", "compare_companies"})
        self.assertEqual(tool_names(agents["news_analyst"]), {"get_company_news"})
        self.assertEqual(tool_names(agents["risk_analyst"]), {"get_portfolio_risk", "compare_scenario_risk"})

    def test_manager_instruction_separates_general_questions_from_portfolio_ones(self) -> None:
        from portfolio_analyzer.agents.manager import INSTRUCTION

        self.assertIn("WITHOUT calling any tool", INSTRUCTION)
        self.assertIn("MUST be a tool call", INSTRUCTION)

    def test_manager_has_no_analysis_tools_of_its_own(self) -> None:
        own = {t.__name__ for t in self.manager.tools if not isinstance(t, AgentTool)}
        self.assertEqual(own, {"get_portfolio_overview", "create_scenario", "refresh_market_data"})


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
            ("financial_analyst", "get_company_fundamentals"),
            ("news_analyst", "get_company_news"),
            ("risk_analyst", "get_portfolio_risk"),
        } <= used)
        state = await chat.state()
        for key in (st.FINANCIAL_FINDINGS, st.NEWS_FINDINGS, st.RISK_FINDINGS):
            self.assertIn("answer", state[key])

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
        self.assertIn("get_company_fundamentals:ok", state[st.FINANCIAL_FINDINGS])
        self.assertIn("get_company_news:ok", state[st.NEWS_FINDINGS])
        self.assertTrue(result.text)

    async def test_failed_news_retrieval_does_not_block_other_specialists(self) -> None:
        chat = await self.chat(news_fails=True)
        result = await chat.ask("analyze my portfolio")

        state = await chat.state()
        self.assertIn("get_portfolio_risk:ok", state[st.RISK_FINDINGS])
        self.assertIn("get_company_fundamentals:ok", state[st.FINANCIAL_FINDINGS])
        self.assertIn("get_company_news:error", state[st.NEWS_FINDINGS])
        self.assertTrue(result.text)

    async def test_failed_specialist_model_is_reported_while_others_complete(self) -> None:
        chat = await self.chat(llm=ScriptedLlm(fail_roles=("News Analyst",)))
        await chat.ask("analyze my portfolio")

        state = await chat.state()
        self.assertIn("could not complete", state[st.NEWS_FINDINGS])
        self.assertIn("get_portfolio_risk:ok", state[st.RISK_FINDINGS])
        self.assertIn("get_company_fundamentals:ok", state[st.FINANCIAL_FINDINGS])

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


if __name__ == "__main__":
    unittest.main()
