import io
import unittest
from decimal import Decimal
from types import SimpleNamespace

from portfolio_analyzer.portfolio import parse_portfolio_csv
from portfolio_analyzer.symbols import resolve_yahoo_symbols
from portfolio_analyzer.tools import state as st
from portfolio_analyzer.tools.financial_tools import make_financial_tools
from portfolio_analyzer.tools.manager_tools import apply_changes, make_manager_tools
from portfolio_analyzer.tools.news_tools import make_news_tools
from portfolio_analyzer.tools.risk_tools import make_risk_tools

from fakes import CSV, make_data

PORTFOLIO = parse_portfolio_csv(io.StringIO(CSV))


def context() -> SimpleNamespace:
    return SimpleNamespace(
        state=st.initial_state(PORTFOLIO, resolve_yahoo_symbols(PORTFOLIO), "EUR")
    )


def tool(tools, name):
    return next(t for t in tools if t.__name__ == name)


class StateTests(unittest.TestCase):
    def test_portfolio_round_trips_through_json_safe_state(self) -> None:
        state = context().state
        self.assertEqual(st.load_portfolio(state), PORTFOLIO)
        self.assertIsInstance(state[st.PORTFOLIO][0]["quantity"], str)

    def test_resolves_csv_symbols_and_passes_unknown_tickers_through(self) -> None:
        state = context().state
        self.assertEqual(st.resolve_symbol(state, "bbb"), "BBB.ST")
        self.assertEqual(st.resolve_symbol(state, "LLY"), "LLY")

    def test_each_conversation_gets_its_own_id(self) -> None:
        self.assertNotEqual(context().state[st.CONVERSATION_ID], context().state[st.CONVERSATION_ID])


class ScenarioTests(unittest.TestCase):
    def test_apply_changes_returns_new_portfolio_and_keeps_original(self) -> None:
        result = apply_changes(PORTFOLIO, [{"symbol": "aaa", "action": "change_percent", "value": "-50"}])
        self.assertEqual(result.holdings[0].quantity, Decimal("5"))
        self.assertEqual(PORTFOLIO.holdings[0].quantity, Decimal("10"))

    def test_remove_and_set_quantity(self) -> None:
        result = apply_changes(PORTFOLIO, [
            {"symbol": "AAA", "action": "remove"},
            {"symbol": "BBB", "action": "set_quantity", "value": "7"},
        ])
        self.assertEqual([h.symbol for h in result.holdings], ["BBB", "CCC"])
        self.assertEqual(result.holdings[0].quantity, Decimal("7"))

    def test_rejects_bad_changes(self) -> None:
        for change in (
            {"symbol": "ZZZ", "action": "remove"},
            {"symbol": "AAA", "action": "explode"},
            {"symbol": "AAA", "action": "change_percent", "value": "-100"},
            {"symbol": "AAA", "action": "set_quantity", "value": "abc"},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                apply_changes(PORTFOLIO, [change])

    def test_cannot_remove_every_holding(self) -> None:
        with self.assertRaises(ValueError):
            apply_changes(PORTFOLIO, [{"symbol": s, "action": "remove"} for s in ("AAA", "BBB", "CCC")])

    def test_create_scenario_tool_leaves_original_portfolio_untouched(self) -> None:
        data, *_ = make_data()
        ctx = context()
        original = [dict(h) for h in ctx.state[st.PORTFOLIO]]

        result = tool(make_manager_tools(data), "create_scenario")(
            "Halve AAA", [{"symbol": "AAA", "action": "change_percent", "value": "-50"}], ctx
        )

        self.assertEqual(result["scenario_id"], "s1")
        self.assertEqual(ctx.state[st.PORTFOLIO], original)
        self.assertEqual(result["quantity_changes"]["AAA"], {"before": "10", "after": "5"})
        self.assertIn("s1", ctx.state[st.SCENARIOS])

    def test_create_scenario_reports_errors_instead_of_raising(self) -> None:
        data, *_ = make_data()
        result = tool(make_manager_tools(data), "create_scenario")(
            "bad", [{"symbol": "ZZZ", "action": "remove"}], context()
        )
        self.assertEqual(result["status"], "error")


class RiskToolTests(unittest.TestCase):
    def test_portfolio_risk_is_calculated_in_python(self) -> None:
        data, *_ = make_data()
        ctx = context()

        result = tool(make_risk_tools(data), "get_portfolio_risk")("", ctx)

        report = result["report"]
        self.assertEqual(result["status"], "ok")
        self.assertAlmostEqual(sum(h["weight_percent"] for h in report["holdings"]), 100, delta=0.05)
        self.assertEqual({h["sector"] for h in report["holdings"]}, {"Technology", "Industrials", "Consumer"})
        self.assertGreater(report["portfolio_risk"]["annualized_volatility_percent"], 0)
        self.assertEqual(len(report["correlations"]), 3)
        self.assertEqual(result["data_retrieval"]["retrieval"], "fresh")

    def test_scenario_comparison_changes_weights_not_the_original(self) -> None:
        data, *_ = make_data()
        ctx = context()
        make_scenario = tool(make_manager_tools(data), "create_scenario")
        make_scenario("Halve AAA", [{"symbol": "AAA", "action": "change_percent", "value": "-50"}], ctx)

        result = tool(make_risk_tools(data), "compare_scenario_risk")("s1", ctx)

        weights = result["differences_after_minus_before"]["weight_percent_by_holding"]
        self.assertLess(weights["AAA"], 0)
        before = {h["symbol"]: h["quantity"] for h in result["before"]["holdings"]}
        after = {h["symbol"]: h["quantity"] for h in result["after"]["holdings"]}
        self.assertEqual(before["AAA"], "10")
        self.assertEqual(after["AAA"], "5")
        self.assertEqual(ctx.state[st.PORTFOLIO][0]["quantity"], "10")

    def test_repeated_calls_reuse_cached_prices(self) -> None:
        data, prices, *_ = make_data()
        ctx = context()
        risk = tool(make_risk_tools(data), "get_portfolio_risk")
        risk("", ctx)
        calls = len(prices.calls)

        second = risk("", ctx)

        self.assertEqual(len(prices.calls), calls)
        self.assertEqual(second["data_retrieval"]["retrieval"], "cache")

    def test_unknown_scenario_raises_keyerror_for_the_agent_error_callback(self) -> None:
        data, *_ = make_data()
        with self.assertRaises(KeyError):
            tool(make_risk_tools(data), "get_portfolio_risk")("s9", context())


class FinancialToolTests(unittest.TestCase):
    def test_empty_symbol_list_means_all_holdings(self) -> None:
        data, _, fundamentals, _ = make_data()
        result = tool(make_financial_tools(data), "get_company_fundamentals")([], context())
        self.assertEqual({c["provider_symbol"] for c in result["companies"]}, {"AAA", "BBB.ST", "CCC.HE"})

    def test_failed_company_is_reported_while_others_return(self) -> None:
        data, *_ = make_data()
        result = tool(make_financial_tools(data), "get_company_fundamentals")(["AAA", "BAD"], context())
        self.assertEqual(result["status"], "ok")
        self.assertEqual([f["symbol"] for f in result["failed"]], ["BAD"])

    def test_compare_companies_validates_peers_and_builds_comparable_metrics(self) -> None:
        data, *_ = make_data()
        result = tool(make_financial_tools(data), "compare_companies")(
            "AAA", ["PEER", "AAA", "not a ticker!", "BAD"], context()
        )
        self.assertEqual(result["status"], "ok")
        self.assertEqual({c["provider_symbol"] for c in result["companies"]}, {"AAA", "PEER"})
        self.assertEqual(result["comparable_metrics"][0]["metric"], "trailing_pe")
        self.assertEqual(len(result["skipped_candidates"]), 2)
        self.assertEqual([f["symbol"] for f in result["failed"]], ["BAD"])


class NewsToolTests(unittest.TestCase):
    def test_news_for_all_holdings(self) -> None:
        data, *_ = make_data()
        result = tool(make_news_tools(data), "get_company_news")([], context())
        self.assertEqual(len(result["companies"]), 3)

    def test_news_failure_is_an_error_result_not_an_exception(self) -> None:
        data, *_ = make_data(news_fails=True)
        result = tool(make_news_tools(data), "get_company_news")([], context())
        self.assertEqual(result["status"], "error")
        self.assertEqual(len(result["failed"]), 3)


class ManagerToolTests(unittest.TestCase):
    def test_refresh_clears_the_conversations_cache(self) -> None:
        data, *_ = make_data()
        ctx = context()
        tool(make_risk_tools(data), "get_portfolio_risk")("", ctx)

        result = tool(make_manager_tools(data), "refresh_market_data")(ctx)

        self.assertGreater(result["cleared_cache_entries"], 0)
        fresh = tool(make_risk_tools(data), "get_portfolio_risk")("", ctx)
        self.assertEqual(fresh["data_retrieval"]["retrieval"], "fresh")

    def test_overview_lists_holdings_and_scenarios(self) -> None:
        data, *_ = make_data()
        ctx = context()
        tools = make_manager_tools(data)
        tool(tools, "create_scenario")("Drop BBB", [{"symbol": "BBB", "action": "remove"}], ctx)

        overview = tool(tools, "get_portfolio_overview")(ctx)

        self.assertEqual(len(overview["holdings"]), 3)
        self.assertEqual(overview["scenarios"], {"s1": "Drop BBB"})


if __name__ == "__main__":
    unittest.main()
