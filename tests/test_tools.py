import io
import unittest
from datetime import date
from decimal import Decimal
from types import SimpleNamespace

from portfolio_analyzer.data.portfolio import parse_portfolio_csv
from portfolio_analyzer.data.symbols import resolve_yahoo_symbols
from portfolio_analyzer.tools import state as st
from portfolio_analyzer.data.fundamentals import FundamentalMetric
from portfolio_analyzer.data.market_data import MarketDataUnavailable
from portfolio_analyzer.tools.financial_tools import describe_basis, make_financial_tools
from portfolio_analyzer.tools.manager_tools import apply_changes, make_manager_tools
from portfolio_analyzer.tools.news_tools import make_news_tools
from portfolio_analyzer.tools.risk_tools import make_risk_tools, scenario_notes

from fakes import CSV, DAYS, NOW, make_data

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

    def test_holding_ticker_accepts_csv_symbol_or_yahoo_ticker_only(self) -> None:
        state = context().state
        self.assertEqual(st.holding_ticker(state, "bbb"), "BBB.ST")
        self.assertEqual(st.holding_ticker(state, "BBB.ST"), "BBB.ST")
        self.assertIsNone(st.holding_ticker(state, "LLY"))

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


class PortfolioValuationToolTests(unittest.TestCase):
    def test_returns_total_and_holding_values_without_fundamentals(self) -> None:
        data, prices, fundamentals, _ = make_data()

        result = tool(make_manager_tools(data), "get_portfolio_valuation")(context())

        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["base_currency"], "EUR")
        self.assertIn("Excludes dividends and cash balances", result["valuation_note"])
        self.assertIn("not total return", result["valuation_note"])
        self.assertAlmostEqual(
            result["total_market_value_base"],
            round(sum(h["market_value_base"] for h in result["holdings"]), 2),
            delta=0.02,
        )
        self.assertEqual(
            {(h["symbol"], h["exchange"]) for h in result["holdings"]},
            {("AAA", "NASDAQ"), ("BBB", "SFB"), ("CCC", "HEL")},
        )
        self.assertTrue(all(h["price_date"] for h in result["holdings"]))
        self.assertEqual(result["data_retrieval"]["retrieval"], "fresh")
        self.assertEqual(fundamentals.calls, [])
        self.assertEqual(set(prices.calls), {"AAA", "BBB.ST", "CCC.HE", "USDEUR", "SEKEUR"})

    def test_reports_missing_price_data_as_an_error(self) -> None:
        data, prices, *_ = make_data()
        original = prices.get_price_history

        def missing_price(symbol, **kwargs):
            if symbol == "AAA":
                raise MarketDataUnavailable("no prices for AAA")
            return original(symbol, **kwargs)

        prices.get_price_history = missing_price
        result = tool(make_manager_tools(data), "get_portfolio_valuation")(context())

        self.assertEqual(result["status"], "error")
        self.assertIn("no prices for AAA", result["message"])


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

    def test_reports_historical_period_frequency_and_retrieval_date(self) -> None:
        data, *_ = make_data(clock=lambda: NOW)

        result = tool(make_risk_tools(data), "get_portfolio_risk")("", context())

        report = result["report"]
        first, last = DAYS[0].isoformat(), DAYS[-1].isoformat()
        self.assertEqual(report["portfolio_risk"]["history_start"], first)
        self.assertEqual(report["portfolio_risk"]["history_end"], last)
        self.assertEqual(report["portfolio_risk"]["return_observations"], len(DAYS) - 1)
        self.assertEqual(report["history"]["frequency"], "1d")
        self.assertEqual(report["history"]["requested_lookback"], "1y")
        self.assertIn("not predictions", report["history"]["note"])
        self.assertEqual({h["history_start"] for h in report["holdings"]}, {first})
        self.assertEqual({c["history_end"] for c in report["correlations"]}, {last})
        self.assertEqual(result["data_retrieval"]["retrieved_at"], NOW.isoformat())

    def test_missing_sector_data_is_reported_as_a_gap_not_hidden(self) -> None:
        data, _, fundamentals, _ = make_data()
        fundamentals.unavailable.add("BBB.ST")

        report = tool(make_risk_tools(data), "get_portfolio_risk")("", context())["report"]

        bbb = next(h for h in report["holdings"] if h["symbol"] == "BBB")
        self.assertEqual(bbb["sector"], "Not reported")
        self.assertTrue(any("BBB" in gap for gap in report["data_gaps"]))

    def test_missing_price_history_returns_an_error_naming_the_holding(self) -> None:
        data, prices, *_ = make_data()
        original = prices.get_price_history

        def failing(symbol, **kwargs):
            if symbol == "AAA":
                raise MarketDataUnavailable("Yahoo has no prices for AAA")
            return original(symbol, **kwargs)

        prices.get_price_history = failing

        result = tool(make_risk_tools(data), "get_portfolio_risk")("", context())

        self.assertEqual(result["status"], "error")
        self.assertIn("AAA", result["message"])
        self.assertNotIn("report", result)

    def test_scenario_comparison_carries_interpretation_notes(self) -> None:
        data, *_ = make_data()
        ctx = context()
        tool(make_manager_tools(data), "create_scenario")(
            "Halve AAA", [{"symbol": "AAA", "action": "change_percent", "value": "-50"}], ctx
        )

        result = tool(make_risk_tools(data), "compare_scenario_risk")("s1", ctx)

        self.assertIn("not predictions", result["interpretation_notes"][0])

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


def peer(ticker, relationship="direct", rationale="Sells similar software."):
    return {"ticker": ticker, "name": f"{ticker} Inc", "relationship": relationship, "rationale": rationale}


class ScenarioNotesTests(unittest.TestCase):
    @staticmethod
    def report(vol, drawdown, hhi):
        return {
            "portfolio_risk": {"annualized_volatility_percent": vol, "maximum_drawdown_percent": drawdown},
            "concentration": {"hhi": hhi},
        }

    def test_explains_lower_volatility_with_a_deeper_drawdown(self) -> None:
        notes = scenario_notes(self.report(17.0, -18.2, 0.14), self.report(16.4, -18.4, 0.14))
        self.assertTrue(any("opposite directions" in n and "peak-to-trough" in n for n in notes))

    def test_no_drawdown_note_when_both_metrics_improve(self) -> None:
        notes = scenario_notes(self.report(17.0, -18.2, 0.14), self.report(16.0, -17.0, 0.14))
        self.assertFalse(any("opposite directions" in n for n in notes))

    def test_explains_higher_concentration_with_lower_volatility(self) -> None:
        notes = scenario_notes(self.report(17.0, -18.2, 0.144), self.report(16.4, -17.0, 0.148))
        self.assertTrue(any("HHI" in n for n in notes))

    def test_always_states_the_historical_limitation(self) -> None:
        self.assertIn("not predictions", scenario_notes(self.report(1, -1, 0.1), self.report(1, -1, 0.1))[0])


class DescribeBasisTests(unittest.TestCase):
    @staticmethod
    def metric(period, end=None):
        return FundamentalMetric("trailing_pe", None, "ratio", None, period, end, "f")

    def test_names_the_period_each_metric_represents(self) -> None:
        end = date(2025, 9, 30)
        self.assertEqual(describe_basis(self.metric("trailing_12_months", end)), "trailing 12 months ending 2025-09-30")
        self.assertEqual(describe_basis(self.metric("most_recent_quarter", end)), "balance as of quarter ending 2025-09-30")
        self.assertIn("forward", describe_basis(self.metric("forward")))
        self.assertIn("current", describe_basis(self.metric("current")))

    def test_does_not_invent_a_missing_end_date(self) -> None:
        self.assertIn("end date not provided", describe_basis(self.metric("trailing_12_months")))


class FinancialToolTests(unittest.TestCase):
    def fundamentals(self, symbols, ctx=None):
        data, *_ = make_data()
        return tool(make_financial_tools(data), "get_company_fundamentals")(symbols, ctx or context())

    def compare(self, subject, peers, data=None):
        data = data or make_data()[0]
        return tool(make_financial_tools(data), "compare_companies")(subject, peers, context())

    def test_empty_symbol_list_means_all_holdings(self) -> None:
        result = self.fundamentals([])
        self.assertEqual({c["provider_symbol"] for c in result["companies"]}, {"AAA", "BBB.ST", "CCC.HE"})

    def test_dates_periods_and_source_are_preserved_without_fabrication(self) -> None:
        company = self.fundamentals(["AAA"])["companies"][0]

        self.assertEqual(company["source"], "fake")
        self.assertEqual(company["retrieved_at"], NOW.isoformat())
        self.assertIsNone(company["report_publication_date"])
        self.assertIn("Not provided", company["report_publication_date_note"])
        metrics = {m["name"]: m for m in company["metrics"]}
        self.assertEqual(metrics["net_income_ttm"]["basis"], "trailing 12 months ending 2025-09-30")
        self.assertEqual(metrics["net_income_ttm"]["period_end"], "2025-09-30")
        self.assertIn("end date not provided", metrics["trailing_pe"]["basis"])
        self.assertIsNone(metrics["trailing_pe"]["period_end"])

    def test_only_portfolio_holdings_can_be_analysed(self) -> None:
        result = self.fundamentals(["AAA", "PEER"])
        self.assertEqual([c["provider_symbol"] for c in result["companies"]], ["AAA"])
        self.assertEqual(result["failed"][0]["symbol"], "PEER")
        self.assertIn("Not a holding", result["failed"][0]["message"])

    def test_unavailable_holding_is_reported_while_others_return(self) -> None:
        data, _, fundamentals, _ = make_data()
        fundamentals.unavailable.add("BBB.ST")
        result = tool(make_financial_tools(data), "get_company_fundamentals")([], context())
        self.assertEqual(result["status"], "ok")
        self.assertEqual([f["symbol"] for f in result["failed"]], ["BBB.ST"])

    def test_same_industry_peer_can_be_a_direct_competitor_candidate(self) -> None:
        result = self.compare("AAA", [peer("PEER")])

        assessment = result["peer_assessments"][0]
        self.assertEqual(assessment["assessed_relationship"], "direct_competitor_candidate")
        self.assertEqual(assessment["yahoo_classification_evidence"], "same_industry")
        self.assertEqual(set(result["comparison"]["periods"]), {"AAA", "PEER"})

    def test_same_sector_peer_is_downgraded_even_if_claimed_direct(self) -> None:
        result = self.compare("AAA", [peer("SAMEIND")])

        assessment = result["peer_assessments"][0]
        self.assertEqual(assessment["claimed_relationship"], "direct")
        self.assertEqual(assessment["yahoo_classification_evidence"], "same_sector_only")
        self.assertEqual(assessment["assessed_relationship"], "broader_industry_peer")

    def test_peer_in_a_different_sector_is_kept_with_a_caveat(self) -> None:
        result = self.compare("AAA", [peer("OILCO"), peer("PEER")])

        assessments = {a["ticker"]: a for a in result["peer_assessments"]}
        self.assertEqual(set(assessments), {"OILCO", "PEER"})
        self.assertEqual(assessments["OILCO"]["assessed_relationship"], "broader_industry_peer")
        self.assertIn("different sector", assessments["OILCO"]["classification_caveat"])
        self.assertIsNone(assessments["PEER"]["classification_caveat"])
        self.assertEqual(result["rejected_candidates"], [])

    def test_rejects_malformed_unsupported_or_unjustified_suggestions(self) -> None:
        cases = {
            "not a ticker!": peer("not a ticker!"),
            "AAA": peer("AAA"),
            "PEER-no-rationale": {"ticker": "PEER", "relationship": "direct", "rationale": " "},
            "PEER-bad-relationship": {"ticker": "PEER", "relationship": "competitor", "rationale": "x"},
        }
        for label, suggestion in cases.items():
            with self.subTest(label):
                result = self.compare("AAA", [suggestion])
                self.assertEqual(result["peer_assessments"], [])
                self.assertEqual(len(result["rejected_candidates"]), 1)

    def test_unavailable_peer_is_rejected_as_unverified_not_compared(self) -> None:
        result = self.compare("AAA", [peer("BAD"), peer("PEER")])

        self.assertEqual([a["ticker"] for a in result["peer_assessments"]], ["PEER"])
        rejected = result["rejected_candidates"][0]
        self.assertEqual(rejected["ticker"], "BAD")
        self.assertEqual(rejected["reason_code"], "no_data_retrieved")
        self.assertIn("No data for BAD", rejected["reason"])
        self.assertIn("not a statement about whether the company is a competitor", rejected["reason"])
        self.assertNotIn("BAD", {c["provider_symbol"] for c in result["profiles"]})

    def test_subject_must_be_a_portfolio_holding(self) -> None:
        result = self.compare("PEER", [peer("AAA")])
        self.assertEqual(result["status"], "error")
        self.assertIn("not a holding", result["message"])


class NewsToolTests(unittest.TestCase):
    def news(self, symbols, **data_kwargs):
        data, *_ = make_data(**data_kwargs)
        return tool(make_news_tools(data), "get_company_news")(symbols, context())

    def test_news_for_all_holdings(self) -> None:
        self.assertEqual(len(self.news([])["companies"]), 3)

    def test_article_metadata_and_citation_are_preserved_from_the_provider(self) -> None:
        article = self.news(["AAA"])["companies"][0]["articles"][0]

        self.assertEqual(article["title"], "AAA announces results")
        self.assertEqual(article["publisher"], "Wire")
        self.assertEqual(article["url"], "https://news.example/AAA/a1")
        self.assertEqual(article["published_at"], NOW.isoformat())
        self.assertEqual(article["missing_metadata"], [])
        self.assertEqual(
            article["citation"],
            "[AAA announces results](https://news.example/AAA/a1) — Wire, 2026-01-15",
        )

    def test_publication_date_and_retrieval_date_are_separate_fields(self) -> None:
        result = self.news(["AAA"])
        self.assertIn("published_at", result["companies"][0]["articles"][0])
        self.assertIn("retrieved_at", result["data_retrieval"][0])
        self.assertNotIn("retrieved_at", result["companies"][0]["articles"][0])

    def test_missing_metadata_is_flagged_and_never_fabricated(self) -> None:
        sparse = self.news(["AAA"], sparse_news=True)["companies"][0]["articles"][1]

        self.assertEqual(sparse["missing_metadata"], ["publisher", "published_at", "url"])
        self.assertIsNone(sparse["url"])
        self.assertIsNone(sparse["publisher"])
        self.assertIsNone(sparse["published_at"])
        self.assertEqual(
            sparse["citation"],
            "Untitled rumour (no link provided) — publisher not provided, publication date not provided",
        )
        self.assertNotIn("http", sparse["citation"])

    def test_news_failure_is_an_error_result_not_an_exception(self) -> None:
        result = self.news([], news_fails=True)
        self.assertEqual(result["status"], "error")
        self.assertEqual(len(result["failed"]), 3)

    def test_only_portfolio_holdings_have_news(self) -> None:
        result = self.news(["AAA", "PEER"])
        self.assertEqual(len(result["companies"]), 1)
        self.assertEqual(result["failed"][0]["symbol"], "PEER")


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
