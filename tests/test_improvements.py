"""Regression tests for the reliability/accuracy review: period-consistent financials, profit
investigation, bank capital, competitor comparison, news, risk contributions, scenarios and
data-retrieval recovery. Everything runs offline."""

import asyncio
import io
import tempfile
import unittest
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd

from portfolio_analyzer.analytics.financials import analyze_financials, comparison_table
from portfolio_analyzer.analytics.metrics import calculate_risk, calculate_valuation
from portfolio_analyzer.app import PortfolioChat
from portfolio_analyzer.data.financial_statements import CompanyStatements
from portfolio_analyzer.data.fundamentals import FundamentalMetric, FundamentalsUnavailable
from portfolio_analyzer.data.market_data import (
    MarketDataError,
    MarketDataUnavailable,
    PriceBar,
    PriceHistory,
    YahooFinanceProvider,
)
from portfolio_analyzer.data.portfolio import Portfolio, PortfolioHolding, parse_portfolio_csv
from portfolio_analyzer.data.research import Page, SearchHit
from portfolio_analyzer.data.service import AnalysisDataUnavailable, MarketDataService
from portfolio_analyzer.agents import financial, manager, news, risk
from portfolio_analyzer.tools import state as st
from portfolio_analyzer.tools.financial_tools import make_financial_tools
from portfolio_analyzer.tools.manager_tools import apply_scenario, make_manager_tools
from portfolio_analyzer.tools.news_tools import classify_article, make_news_tools
from portfolio_analyzer.tools.risk_tools import make_risk_tools

from fakes import (
    CSV, NOW, FakeFundamentals, FakeResearch, FakeStatements, ScriptedLlm, make_data,
)
from test_tools import context, tool

TODAY = date(2025, 12, 1)
QUARTERS = [date(2023, 12, 31), date(2024, 3, 31), date(2024, 6, 30), date(2024, 9, 30),
            date(2024, 12, 31), date(2025, 3, 31), date(2025, 6, 30), date(2025, 9, 30)]
PRIOR, CURRENT = QUARTERS[:4], QUARTERS[4:]


def statements(prior: dict, current: dict, annual=None) -> CompanyStatements:
    """Quarterly statements from per-quarter amounts for the prior and current four quarters."""
    quarterly = {
        label: {**{d: prior[label] for d in PRIOR}, **{d: current[label] for d in CURRENT}}
        for label in prior
    }
    return CompanyStatements("AAA", annual or {}, quarterly, "fake", NOW)


def analyse(stmts, fundamentals=None):
    fundamentals = fundamentals or FakeFundamentals().get_company_fundamentals("AAA")
    return analyze_financials(fundamentals, stmts, today=TODAY)


def figures(result):
    return {f.name: f for group in result.groups.values() for f in group}


# --------------------------------------------------------------------------------------
# 1. Financial period consistency, CapEx / FCF interpretation (Alphabet regression case)

class AlphabetCapexTests(unittest.TestCase):
    def setUp(self) -> None:
        base = {"Total Revenue": 100.0, "Operating Income": 30.0, "Other Income Expense": 0.0, "Pretax Income": 30.0,
                "Tax Provision": 6.0, "Net Income": 24.0, "Operating Cash Flow": 30.0, "Capital Expenditure": -10.0}
        heavy = {**base, "Total Revenue": 115.0, "Operating Cash Flow": 40.0, "Capital Expenditure": -35.0,
                 "Other Income Expense": 20.0, "Pretax Income": 50.0, "Tax Provision": 8.0, "Net Income": 42.0}
        annual = {
            "Operating Cash Flow": {date(2024, 12, 31): 120.0, date(2023, 12, 31): 100.0},
            "Capital Expenditure": {date(2024, 12, 31): -40.0, date(2023, 12, 31): -30.0},
            "Total Revenue": {date(2024, 12, 31): 400.0, date(2023, 12, 31): 360.0},
            "Net Income": {date(2024, 12, 31): 96.0, date(2023, 12, 31): 90.0},
        }
        self.result = analyse(statements(base, heavy, annual))
        self.figs = figures(self.result)

    def test_growth_compares_ttm_with_previous_year_ttm_never_with_a_fiscal_year(self) -> None:
        capex = self.figs["capital_expenditure_growth_ttm_yoy"]
        self.assertAlmostEqual(capex.value, 140 / 40 - 1)
        self.assertIn("trailing 12 months ending 2025-09-30", capex.basis)
        self.assertIn("previous-year TTM ending 2024-09-30", capex.basis)
        self.assertNotIn("fiscal year", capex.basis)
        self.assertAlmostEqual(self.figs["capital_expenditure_growth_fy"].value, 40 / 30 - 1)
        self.assertIn("fiscal year ending 2024-12-31 vs prior fiscal year", self.figs["capital_expenditure_growth_fy"].basis)

    def test_no_growth_figure_mixes_fiscal_year_and_ttm(self) -> None:
        for figure in self.result.groups["growth"]:
            self.assertFalse("fiscal year" in figure.basis and "trailing 12 months" in figure.basis, figure.name)

    def test_developments_use_comparable_periods(self) -> None:
        by_code = {d.code: d for d in self.result.developments}
        surge = by_code["capital_expenditure_surge"].summary
        self.assertIn("previous-year TTM ending 2024-09-30", surge)
        self.assertNotIn("fiscal year", surge)
        self.assertIn("free_cash_flow_deterioration", by_code)
        for development in self.result.developments:
            self.assertFalse("TTM" in development.summary and "fiscal year" in development.summary, development.code)

    def test_cash_flow_context_explains_fcf_capex_and_the_non_operating_distortion(self) -> None:
        context_ = self.result.cash_flow_context
        self.assertIn("operating cash flow minus capital expenditure", context_["definition"])
        self.assertEqual(context_["capex_share_of_operating_cash_flow"], "88%")
        notes = " ".join(context_["interpretation_notes"])
        self.assertIn("directly", notes)
        self.assertIn("does not by itself show that earnings are being reinvested", notes)
        self.assertIn("not evidence that CapEx caused the revenue growth", notes)
        self.assertIn("hypotheses", notes)
        self.assertIn("non_operating_income", context_)
        reported = float(context_["fcf_conversion_reported_net_income"].rstrip("x"))
        adjusted = float(context_["fcf_conversion_excluding_non_operating_approx"].rstrip("x"))
        self.assertGreater(adjusted, reported)  # the gains depress reported conversion
        self.assertIn("approximations", notes)

    def test_optional_growth_figures_are_not_listed_as_unavailable(self) -> None:
        # one fiscal year of annual data and no prior-year TTM: growth cannot be computed
        base = FakeStatements().get_company_statements("AAA")
        annual = {k: {d: v for d, v in s.items() if d == date(2024, 12, 31)} for k, s in base.annual.items()}
        five = {k: {d: v for d, v in s.items() if d >= QUARTERS[3]} for k, s in base.quarterly.items()}
        result = analyse(CompanyStatements("AAA", annual, five, "fake", NOW))
        growth_names = [n for n in result.unavailable if n.endswith("_ttm_yoy") or n in (
            "operating_income_growth_fy", "operating_cash_flow_growth_fy", "capital_expenditure_growth_fy", "free_cash_flow_growth_fy")]
        self.assertEqual(growth_names, [])
        self.assertTrue(result.comparability_notes)  # the limitation is explained there instead
        self.assertNotIn("capital_expenditure_growth_fy", figures(result))

    def test_missing_prior_year_ttm_is_explained_not_replaced_by_a_mixed_growth_rate(self) -> None:
        current = statements({"Operating Cash Flow": 30.0, "Capital Expenditure": -10.0, "Total Revenue": 100.0},
                             {"Operating Cash Flow": 40.0, "Capital Expenditure": -35.0, "Total Revenue": 100.0})
        five = {label: {d: v for d, v in series.items() if d >= QUARTERS[3]} for label, series in current.quarterly.items()}
        result = analyse(CompanyStatements("AAA", {}, five, "fake", NOW))
        self.assertNotIn("capital_expenditure_growth_ttm_yoy", figures(result))
        self.assertNotIn("capital_expenditure_growth_ttm_yoy", result.unavailable)  # explained by the notes instead
        self.assertTrue(any("previous-year TTM is unavailable" in n or "Growth versus the previous-year TTM is unavailable" in n
                            for n in result.comparability_notes))
        self.assertEqual([d for d in result.developments if d.code == "capital_expenditure_surge"], [])


# --------------------------------------------------------------------------------------
# 2./3. Profitability investigation (Essity, Novo Nordisk regression cases)

def below_operating_decline():
    prior = {"Total Revenue": 1000.0, "Operating Income": 100.0, "Interest Expense": 5.0, "Pretax Income": 95.0,
             "Tax Provision": 20.0, "Net Income": 72.5}
    current = {**prior, "Interest Expense": 15.0, "Pretax Income": 70.0, "Tax Provision": 25.0, "Net Income": 42.5}
    return statements(prior, current)


class ProfitBridgeTests(unittest.TestCase):
    def test_essity_style_decline_below_stable_operating_income_is_traced_to_the_statement_items(self) -> None:
        result = analyse(below_operating_decline())
        ttm = next(c for c in result.profit_bridge["comparisons"] if c["comparison"].startswith("TTM"))
        attribution = {a["item"]: a for a in ttm["net_income_change_attribution"]}
        self.assertEqual(attribution["operating_income"]["contribution_to_net_income_change"], "USD 0")
        self.assertEqual(attribution["items_below_operating_income"]["contribution_to_net_income_change"], "-USD 100")
        self.assertEqual(attribution["tax"]["contribution_to_net_income_change"], "-USD 20")
        self.assertEqual(ttm["origin_of_net_income_change"], "mainly_below_operating_income")
        self.assertEqual(attribution["items_below_operating_income"]["share_of_net_income_change_percent"], "83%")
        self.assertTrue(any("Operating margin: 10.0% -> 10.0%" in f for f in ttm["findings"]))
        self.assertTrue(any("Effective tax rate" in f for f in ttm["findings"]))
        self.assertIn("not WHY", result.profit_bridge["note"])
        self.assertIn("net_income_decline", {d.code for d in result.developments})
        self.assertTrue(any("exceptional" in l for l in ttm["limitations"]))  # no unusual-items line: said, not guessed

    def test_the_attribution_adds_up_to_the_net_income_change(self) -> None:
        result = analyse(below_operating_decline())
        ttm = result.profit_bridge["comparisons"][0]
        numbers = [float(a["contribution_to_net_income_change"].replace("USD ", "")) for a in ttm["net_income_change_attribution"]]
        self.assertAlmostEqual(sum(numbers), (42.5 - 72.5) * 4)

    def test_an_operating_decline_is_not_called_non_operational(self) -> None:
        prior = {"Total Revenue": 1000.0, "Operating Income": 100.0, "Pretax Income": 100.0, "Tax Provision": 20.0, "Net Income": 80.0}
        current = {**prior, "Operating Income": 60.0, "Pretax Income": 60.0, "Tax Provision": 12.0, "Net Income": 48.0}
        ttm = analyse(statements(prior, current)).profit_bridge["comparisons"][0]
        self.assertEqual(ttm["origin_of_net_income_change"], "mainly_operating_income")

    def test_cost_ratios_are_reported_when_available(self) -> None:
        prior = {"Total Revenue": 1000.0, "Operating Income": 100.0, "Pretax Income": 100.0, "Tax Provision": 20.0,
                 "Net Income": 80.0, "Selling General And Administration": 200.0}
        current = {**prior, "Selling General And Administration": 260.0, "Operating Income": 40.0, "Pretax Income": 40.0,
                   "Tax Provision": 8.0, "Net Income": 32.0}
        ratios = analyse(statements(prior, current)).profit_bridge["comparisons"][0]["cost_ratios_to_revenue"]
        self.assertEqual(ratios, [{"item": "selling_general_administration_to_revenue", "current": "26.0%", "prior": "20.0%"}])

    def test_novo_style_detailed_output_carries_bridge_cash_flow_context_and_period_notes(self) -> None:
        data, *_ = make_data(statements_provider=FakeStatements())
        result = tool(make_financial_tools(data), "get_financial_analysis")(["AAA"], "detailed", context())
        company = result["companies"][0]
        self.assertIsNotNone(company["profit_bridge"])
        self.assertIsNotNone(company["cash_flow_context"])
        self.assertTrue(company["period_comparability_notes"])
        self.assertIn("not a growth rate", " ".join(company["period_comparability_notes"]))
        summary = tool(make_financial_tools(data), "get_financial_analysis")(["AAA"], "summary", context())["companies"][0]
        self.assertNotIn("profit_bridge", summary)  # concise mode stays concise


# --------------------------------------------------------------------------------------
# 4. Alphabet vs Amazon period consistency

class PeerStatements(FakeStatements):
    def __init__(self, drop_latest=0, no_quarters=False):
        super().__init__()
        self.drop_latest, self.no_quarters = drop_latest, no_quarters

    def get_company_statements(self, symbol):
        base = super().get_company_statements(symbol)
        if symbol != "PEER":
            return base
        if self.no_quarters:
            return CompanyStatements(symbol, base.annual, {}, "fake", NOW)
        keep = sorted(next(iter(base.quarterly.values())))[: -self.drop_latest or None]
        quarterly = {k: {d: v for d, v in series.items() if d in keep} for k, series in base.quarterly.items()}
        return CompanyStatements(symbol, base.annual, quarterly, "fake", NOW)


class PeriodConsistencyComparisonTests(unittest.TestCase):
    def compare(self, provider):
        data, *_ = make_data(statements_provider=provider)
        peers = [{"ticker": "PEER", "name": "PEER Inc", "relationship": "direct", "rationale": "Same products."}]
        return tool(make_financial_tools(data), "compare_companies")("AAA", peers, context())

    def rows(self, result):
        return {r["metric"]: r for r in result["comparison"]["rows"]}

    def test_aligned_ttm_periods_are_marked_comparable(self) -> None:
        rows = self.rows(self.compare(PeerStatements()))
        self.assertTrue(rows["net_margin_ttm"]["comparable_periods"])
        self.assertTrue(rows["revenue_growth_ttm_yoy"]["comparable_periods"])

    def test_different_ttm_ends_are_flagged_and_strong_conclusions_discouraged(self) -> None:
        result = self.compare(PeerStatements(drop_latest=3))
        row = self.rows(result)["net_margin_ttm"]
        self.assertFalse(row["comparable_periods"])
        self.assertIn("Period ends differ", row["comparability_note"])
        self.assertIn("draw no strong conclusion", " ".join(result["comparison"]["notes"]))
        self.assertFalse(result["comparison"]["period_alignment"]["comparable"])

    def test_company_with_only_fiscal_year_data_is_disclosed_not_mixed_in(self) -> None:
        result = self.compare(PeerStatements(no_quarters=True))
        rows = self.rows(result)
        if "net_margin_ttm" in rows:
            self.assertFalse(rows["net_margin_ttm"]["comparable_periods"])
            self.assertIn("Not available for PEER", rows["net_margin_ttm"]["comparability_note"])
        self.assertIn("No trailing-12-month figures", " ".join(result["comparison"]["period_alignment"]["notes"]))

    def test_instruction_demands_like_for_like_periods(self) -> None:
        text = " ".join(financial.INSTRUCTION.split())
        self.assertIn("comparable_periods", text)
        self.assertIn("Never compute or describe growth between a fiscal year and a TTM period", text)


# --------------------------------------------------------------------------------------
# 5. Atlas Copco style competitor comparison

class CompetitorComparisonTests(unittest.TestCase):
    def compare(self, peers, subject="BBB", **kwargs):
        data, *_ = make_data(**kwargs)
        return tool(make_financial_tools(data), "compare_companies")(subject, peers, context())

    @staticmethod
    def peer(ticker, name=None, relationship="direct"):
        return {"ticker": ticker, "name": name or f"{ticker} Inc", "relationship": relationship, "rationale": "Competes in compressors."}

    def test_a_non_holding_competitor_is_compared(self) -> None:
        result = self.compare([self.peer("RIVAL.ST")])
        self.assertEqual(result["companies_compared"], ["BBB.ST", "RIVAL.ST"])
        self.assertEqual(result["peer_assessments"][0]["assessed_relationship"], "direct_competitor_candidate")
        self.assertEqual(result["limitations"], [])
        self.assertIsNotNone(result["comparison"])

    def test_failed_retrieval_gives_a_specific_reason_not_a_portfolio_holding_refusal(self) -> None:
        result = self.compare([self.peer("GONE.ST"), self.peer("RIVAL.ST")])
        rejected = result["rejected_candidates"][0]
        self.assertEqual(rejected["reason_code"], "no_data_retrieved")
        self.assertIn("No data for GONE.ST", rejected["reason"])
        self.assertNotIn("holding", rejected["reason"].lower())
        self.assertEqual(result["companies_compared"], ["BBB.ST", "RIVAL.ST"])

    def test_when_nothing_can_be_compared_the_limitations_say_peers_need_not_be_holdings(self) -> None:
        result = self.compare([self.peer("GONE.ST")])
        self.assertEqual(result["status"], "ok")
        self.assertIsNone(result["comparison"])
        self.assertIn("do NOT need to be portfolio holdings", result["limitations"][0])

    def test_a_peer_with_unavailable_statements_is_excluded_with_a_reason(self) -> None:
        provider = FakeStatements()
        provider.unavailable.add("RIVAL.ST")
        result = self.compare([self.peer("RIVAL.ST")], statements_provider=provider)
        self.assertEqual(result["failed"][0]["effect"], "excluded from the comparison table")
        self.assertEqual(result["companies_compared"], ["BBB.ST"])

    def test_wrong_ticker_is_still_caught(self) -> None:
        result = self.compare([self.peer("RIVAL.ST", name="Completely Different")])
        self.assertEqual(result["rejected_candidates"][0]["reason_code"], "ticker_name_mismatch")

    def test_instructions_allow_competitors_that_are_not_holdings(self) -> None:
        text = " ".join(financial.INSTRUCTION.split())
        self.assertIn("do NOT need to be portfolio holdings", text)
        self.assertIn("never claim the companies cannot be analysed because they are not holdings", text)

    def test_the_summary_table_for_a_comparison_lists_only_the_compared_companies(self) -> None:
        data, *_ = make_data()
        ctx = context()
        tool(make_financial_tools(data), "compare_companies")("BBB", [self.peer("RIVAL.ST")], ctx)
        from portfolio_analyzer.app import _detailed_company_summaries
        table = _detailed_company_summaries(ctx.state)
        symbols = [l.split("|")[1].strip().split(" ")[0] for l in table.splitlines() if l.startswith("| ") and not l.startswith("| Company")]
        self.assertEqual(symbols, ["BBB.ST", "RIVAL.ST"])
        self.assertIn("(comparison company)", table)


# --------------------------------------------------------------------------------------
# 6. JPMorgan CET1 and regulatory requirements

BANK_PAGE = (
    "AAA reported a Common Equity Tier 1 (CET1) capital ratio of 15.7% under the Standardized approach at September 30, 2025. "
    "The CET1 ratio requirement includes the 4.5% minimum, a stress capital buffer of 3.3% and a G-SIB surcharge of 4.5%, "
    "because AAA is a global systemically important bank. "
) * 2


class BankCapitalTests(unittest.TestCase):
    url = "https://www.aaa.com/investors/q3-financial-supplement"

    def retrieved(self):
        page = Page(self.url, "AAA Q3 financial supplement", BANK_PAGE, date(2025, 10, 14), NOW)
        data, *_ = make_data(research_client=FakeResearch([SearchHit("supplement", self.url)], {self.url: page}))
        ctx = context()
        tools = make_financial_tools(data)
        research = asyncio.run(tool(tools, "research_financial_development")(
            "AAA", "CET1 ratio and regulatory capital requirements",
            ["CET1 ratio", "stress capital buffer", "G-SIB surcharge"], ctx, "Q3 2025"))
        return tools, ctx, research

    def assess(self, tools, ctx, **overrides):
        args = dict(symbol="AAA", cet1_ratio_percent=15.7, cet1_period="Q3 2025", cet1_source_url=self.url,
                    minimum_cet1_percent=4.5, requirement_period="Q3 2025", requirement_source_url=self.url,
                    tool_context=ctx, stress_capital_buffer_percent=3.3, gsib_surcharge_percent=4.5,
                    countercyclical_buffer_percent=0.0, approach="Standardized")
        args.update(overrides)
        return tool(tools, "assess_bank_capital")(**args)

    def test_cet1_text_is_retrieved_from_an_official_source_and_cited(self) -> None:
        _, _, research = self.retrieved()
        self.assertEqual(research["status"], "ok")
        passages = " ".join(p["text"] for s in research["sources"] for p in s["passages"])
        self.assertIn("15.7%", passages)
        self.assertIn("stress capital buffer of 3.3%", passages)

    def test_buffer_is_computed_in_python_from_the_requirement_components(self) -> None:
        tools, ctx, _ = self.retrieved()
        result = self.assess(tools, ctx)
        self.assertEqual(result["total_requirement_percent"], 12.3)
        self.assertEqual(result["capital_buffer_percentage_points"], 3.4)
        self.assertEqual(result["buffer_over_minimum_only_percentage_points"], 11.2)
        self.assertTrue(result["meets_requirement"])
        self.assertTrue(result["requirement_complete"])
        self.assertTrue(result["sources"]["cet1"]["retrieved_by_research"])
        self.assertEqual(result["warnings"], [])

    def test_missing_components_make_the_buffer_an_upper_bound_and_are_named(self) -> None:
        tools, ctx, _ = self.retrieved()
        result = self.assess(tools, ctx, gsib_surcharge_percent=None)
        self.assertFalse(result["requirement_complete"])
        self.assertIsNone(result["requirement_components_percent"]["gsib_surcharge"])
        self.assertTrue(any("gsib_surcharge" in w and "upper bound" in w for w in result["warnings"]))

    def test_an_unstated_countercyclical_buffer_is_missing_not_zero(self) -> None:
        tools, ctx, _ = self.retrieved()
        result = self.assess(tools, ctx, countercyclical_buffer_percent=None)
        self.assertFalse(result["requirement_complete"])
        self.assertTrue(any("countercyclical_buffer" in w for w in result["warnings"]))

    def test_unretrieved_source_urls_are_not_presented_as_confirmed(self) -> None:
        tools, ctx, _ = self.retrieved()
        result = self.assess(tools, ctx, cet1_source_url="https://made-up.example/cet1")
        self.assertFalse(result["sources"]["cet1"]["retrieved_by_research"])
        self.assertTrue(any("not retrieved" in w for w in result["warnings"]))

    def test_implausible_numbers_and_non_holdings_are_rejected(self) -> None:
        tools, ctx, _ = self.retrieved()
        self.assertEqual(self.assess(tools, ctx, cet1_ratio_percent=157)["status"], "error")
        self.assertEqual(self.assess(tools, ctx, symbol="PEER")["status"], "error")

    def test_instructions_forbid_silent_substitution_and_require_sources(self) -> None:
        text = " ".join(financial.INSTRUCTION.split())
        self.assertIn("assess_bank_capital", text)
        self.assertIn("Never silently substitute generic metrics", text)
        self.assertIn("G-SIB surcharge", text)
        self.assertIn("say exactly what is missing", text)


# --------------------------------------------------------------------------------------
# 7./8. News

class GeneralNewsTests(unittest.TestCase):
    def search(self, name, ticker, **kwargs):
        data, *_ = make_data(**kwargs)
        ctx = context()
        return tool(make_news_tools(data), "search_company_news")(name, ticker, ctx), ctx

    def test_news_about_a_company_outside_the_portfolio_can_be_searched(self) -> None:
        result, ctx = self.search("PEER", "PEER")
        self.assertEqual(result["status"], "ok")
        self.assertFalse(result["portfolio_holding"])
        self.assertEqual(result["resolved_company"], "PEER Inc")
        self.assertEqual(result["company"]["articles"][0]["url"], "https://news.example/PEER/a1")
        self.assertEqual(st.unverified_links("see https://news.example/PEER/a1", ctx.state), [])

    def test_identity_that_cannot_be_verified_is_disclosed_but_news_is_still_returned(self) -> None:
        result, _ = self.search("Nvidia", "NVDA")
        self.assertEqual(result["status"], "ok")
        self.assertIsNone(result["resolved_company"])
        self.assertIn("could not be verified", result["identity_note"])

    def test_a_ticker_resolving_to_a_different_company_is_refused(self) -> None:
        result, _ = self.search("Nvidia", "PEER")
        self.assertEqual(result["status"], "error")
        self.assertIn("probably the wrong ticker", result["message"])

    def test_invalid_ticker_and_news_failure_are_errors_not_exceptions(self) -> None:
        self.assertEqual(self.search("X", "not a ticker!")[0]["status"], "error")
        self.assertEqual(self.search("PEER", "PEER", news_fails=True)[0]["status"], "error")

    def test_portfolio_news_stays_limited_to_holdings(self) -> None:
        data, *_ = make_data()
        result = tool(make_news_tools(data), "get_company_news")(["AAA", "PEER"], context())
        self.assertEqual(result["failed"][0]["symbol"], "PEER")

    def test_instructions_stop_offering_a_search_that_is_then_refused(self) -> None:
        text = " ".join(news.INSTRUCTION.split())
        self.assertIn("search_company_news", text)
        self.assertIn("never offer a general news search you do not perform", text.lower())
        self.assertIn("delegate it, do not refuse", " ".join(manager.INSTRUCTION.split()))

    def test_the_overview_news_analyst_cannot_search_outside_the_portfolio(self) -> None:
        data, *_ = make_data()
        tools = {t.__name__ for t in news.create_news_analyst(ScriptedLlm(), data, overview=True).tools}
        self.assertEqual(tools, {"get_company_news"})

    def test_a_scripted_turn_can_reach_the_news_analyst(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            csv = Path(directory) / "p.csv"
            csv.write_text(CSV, encoding="utf-8")

            async def run():
                data, *_ = make_data()
                chat = PortfolioChat(model=ScriptedLlm(), data=data)
                await chat.start(csv)
                return await chat.ask("Any news on the portfolio?")

            result = asyncio.run(run())
        self.assertEqual(result.agents_consulted, ["news_analyst"])


class NewsMaterialityTests(unittest.TestCase):
    def test_analyst_commentary_and_stock_picking_are_low_materiality_opinion(self) -> None:
        for title in ("Analyst raises price target on Acme", "3 top stocks to buy now", "Acme upgraded to overweight"):
            with self.subTest(title):
                hint = classify_article(title, None)
                self.assertEqual(hint["evidence_type_hint"], "analyst_opinion")
                self.assertEqual(hint["materiality_hint"], "low")

    def test_speculation_is_distinguished_from_confirmed_events(self) -> None:
        self.assertEqual(classify_article("Acme reportedly in talks to acquire rival", None)["evidence_type_hint"], "speculative")
        confirmed = classify_article("Acme announces acquisition of rival", None)
        self.assertEqual(confirmed["evidence_type_hint"], "reported")
        self.assertEqual(confirmed["materiality_hint"], "likely_material")
        self.assertEqual(classify_article("Acme cuts full-year guidance after weak quarter", None)["topic_hint"], "earnings or guidance")

    def test_items_without_business_keywords_are_low_materiality(self) -> None:
        self.assertEqual(classify_article("Acme logo redesigned", None)["materiality_hint"], "low")

    def test_articles_carry_the_assessment_and_only_retrieved_links_are_verified(self) -> None:
        data, *_ = make_data()
        ctx = context()
        result = tool(make_news_tools(data), "get_company_news")(["AAA"], ctx)
        article = result["companies"][0]["articles"][0]
        self.assertIn("materiality_hint", article["assessment"])
        self.assertIn("Keyword heuristic only", article["assessment"]["note"])
        text = f"{article['citation']} and [invented](https://news.example/AAA/a99)"
        self.assertEqual(st.unverified_links(text, ctx.state), ["https://news.example/AAA/a99"])

    def test_instruction_demands_materiality_labels_and_reasons(self) -> None:
        text = " ".join(news.INSTRUCTION.split())
        for phrase in ("materiality", "A recent mention is not an important development", "analyst opinion", "speculative", "why it matters"):
            self.assertIn(phrase, text)


# --------------------------------------------------------------------------------------
# 9. Actual risk contributions

def synthetic_history(symbol, returns):
    prices = 100 * np.cumprod(1 + np.asarray(returns))
    start = date(2025, 1, 1)
    bars = tuple(PriceBar(start + timedelta(days=i), float(p), float(p)) for i, p in enumerate(prices))
    return PriceHistory(symbol, bars, "synthetic", NOW)


def orthogonal_returns(n, daily_vol):
    t = np.arange(n)
    a, b = np.sin(2 * np.pi * 5 * t / n), np.cos(2 * np.pi * 5 * t / n)
    standardise = lambda x: (x - x.mean()) / x.std(ddof=1)  # noqa: E731
    return standardise(a) * daily_vol[0], standardise(b) * daily_vol[1]


class RiskContributionTests(unittest.TestCase):
    def build(self, quantities=(10, 90)):
        high, low = orthogonal_returns(250, (0.03, 0.01))
        portfolio = Portfolio(holdings=tuple(
            PortfolioHolding(symbol=s, exchange="X", quantity=Decimal(q), average_cost_per_share=Decimal(100), currency="EUR")
            for s, q in zip(("HIGHVOL", "LOWVOL"), quantities)))
        histories = {("HIGHVOL", "X"): synthetic_history("H", high), ("LOWVOL", "X"): synthetic_history("L", low)}
        valuation = calculate_valuation(portfolio, histories, {"EUR": Decimal(1)}, base_currency="EUR")
        return calculate_risk(portfolio, valuation, histories, {}), valuation

    def test_a_volatile_small_holding_is_not_the_largest_risk_contributor(self) -> None:
        risk, _ = self.build()
        by_symbol = {c.symbol: c for c in risk.contributions}
        high, low = by_symbol["HIGHVOL"], by_symbol["LOWVOL"]
        self.assertGreater(high.standalone_volatility_percent, low.standalone_volatility_percent)
        self.assertEqual(risk.contributions[0].symbol, "LOWVOL")  # ranked by contribution, not volatility
        # uncorrelated assets: contribution = w^2 sigma^2 / portfolio variance (weights at the last prices differ slightly)
        w_high = high.weight_percent / 100
        expected = w_high**2 * 0.03**2 / (w_high**2 * 0.03**2 + (1 - w_high) ** 2 * 0.01**2) * 100
        self.assertAlmostEqual(high.contribution_percent, expected, delta=0.3)

    def test_contributions_add_up_to_the_totals(self) -> None:
        risk, _ = self.build()
        self.assertAlmostEqual(sum(c.contribution_percent for c in risk.contributions), 100.0, places=6)
        self.assertAlmostEqual(sum(c.contribution_to_volatility_percent for c in risk.contributions),
                               risk.annualized_volatility_percent, places=6)

    def test_correlation_is_accounted_for(self) -> None:
        returns, _ = orthogonal_returns(250, (0.02, 0.02))
        portfolio = Portfolio(holdings=tuple(
            PortfolioHolding(symbol=s, exchange="X", quantity=Decimal(10), average_cost_per_share=Decimal(100), currency="EUR")
            for s in ("A", "B")))
        histories = {("A", "X"): synthetic_history("A", returns), ("B", "X"): synthetic_history("B", returns)}  # identical
        valuation = calculate_valuation(portfolio, histories, {"EUR": Decimal(1)}, base_currency="EUR")
        risk = calculate_risk(portfolio, valuation, histories, {})
        for c in risk.contributions:
            self.assertAlmostEqual(c.correlation_with_portfolio, 1.0, places=6)
            self.assertAlmostEqual(c.contribution_percent, 50.0, places=4)

    def test_too_little_history_discloses_the_limitation(self) -> None:
        from portfolio_analyzer.tools.risk_tools import _contributions_report
        risk, _ = self.build()
        report = _contributions_report(replace(risk, contributions=()))
        self.assertFalse(report["available"])
        self.assertIn("could not be calculated", report["limitation"])

    def test_the_risk_tool_reports_a_ranking_with_absolute_and_percentage_contributions(self) -> None:
        data, *_ = make_data()
        result = tool(make_risk_tools(data), "get_portfolio_risk")("", context())
        section = result["report"]["risk_contributions"]
        self.assertTrue(section["available"])
        ranking = section["ranking_most_to_least"]
        self.assertEqual([r["rank"] for r in ranking], [1, 2, 3])
        self.assertAlmostEqual(sum(r["contribution_percent_of_total_risk"] for r in ranking), 100.0, delta=0.05)
        self.assertAlmostEqual(sum(r["contribution_to_volatility_percent_points"] for r in ranking),
                               result["report"]["portfolio_risk"]["annualized_volatility_percent"], delta=0.05)
        shares = [r["contribution_percent_of_total_risk"] for r in ranking]
        self.assertEqual(shares, sorted(shares, reverse=True))
        notes = " ".join(section["notes"])
        self.assertIn("never by standalone volatility or weight alone", notes)
        self.assertIn("not a guaranteed hedge", notes)
        self.assertIn("not that stock's contribution", notes)

    def test_instruction_separates_volatility_drawdown_and_contribution(self) -> None:
        text = " ".join(risk.INSTRUCTION.split())
        self.assertIn("contribution_percent_of_total_risk", text)
        self.assertIn("Never call a holding the largest risk contributor from its volatility and weight alone", text)
        self.assertIn("not a guaranteed hedge", text)


# --------------------------------------------------------------------------------------
# 10. Scenarios: follow-ups, price moves, isolation from the real portfolio

class ScenarioTests(unittest.TestCase):
    def setUp(self) -> None:
        self.data, *_ = make_data()
        self.ctx = context()
        self.tools = make_manager_tools(self.data)
        self.original = [dict(h) for h in self.ctx.state[st.PORTFOLIO]]
        self.create = tool(self.tools, "create_scenario")

    def test_a_follow_up_keeps_every_other_assumption(self) -> None:
        first = self.create("AAA -20% price, BBB halved", [
            {"symbol": "AAA", "action": "price_change_percent", "value": "-20"},
            {"symbol": "BBB", "action": "change_percent", "value": "-50"}], self.ctx)
        second = self.create("AAA -40% price, BBB halved", [
            {"symbol": "AAA", "action": "price_change_percent", "value": "-40"}], self.ctx, base_scenario_id=first["scenario_id"])

        self.assertEqual(second["based_on"], "s1")
        _, portfolio = st.load_scenario(self.ctx.state, "s2")
        quantities = {h.symbol: h.quantity for h in portfolio.holdings}
        self.assertEqual(quantities, {"AAA": Decimal(10), "BBB": Decimal(25), "CCC": Decimal(100)})  # BBB halving retained
        self.assertEqual(st.load_scenario_price_changes(self.ctx.state, "s2"), {"AAA": Decimal(-40)})  # replaced, not stacked
        self.assertEqual(st.load_scenario_price_changes(self.ctx.state, "s1"), {"AAA": Decimal(-20)})  # earlier scenario intact
        self.assertEqual(second["assumptions"]["assumed_instantaneous_price_changes_percent"], {"AAA": "-40"})
        self.assertEqual(second["assumptions"]["quantity_changes_vs_real_portfolio"]["BBB"], {"before": "50", "after": "25"})

    def test_20_percent_price_decline_then_10_percent_follow_up(self) -> None:
        risk_tool = tool(make_risk_tools(self.data), "compare_scenario_risk")
        self.create("BBB halved, AAA -20% price", [
            {"symbol": "BBB", "action": "change_percent", "value": "-50"},
            {"symbol": "AAA", "action": "price_change_percent", "value": "-20"}], self.ctx)

        # a price decline changes the assumed price only: shares and average cost stay as loaded
        _, scenario = st.load_scenario(self.ctx.state, "s1")
        aaa = next(h for h in scenario.holdings if h.symbol == "AAA")
        self.assertEqual(aaa.quantity, Decimal(10))
        self.assertEqual(aaa.average_cost_per_share, Decimal("100.00"))
        self.assertEqual(st.load_scenario_price_changes(self.ctx.state, "s1"), {"AAA": Decimal(-20)})

        snapshot = self.data.get_snapshot("c", st.load_portfolio(self.ctx.state), st.load_provider_symbols(self.ctx.state), "EUR").value
        close = snapshot.price_histories[("AAA", "NASDAQ")].latest.close
        fx = snapshot.current_fx_rates_to_base["USD"]

        def aaa_value(scenario_id):
            report = risk_tool(scenario_id, self.ctx)["after"]
            return next(h for h in report["holdings"] if h["symbol"] == "AAA")["market_value_base"]

        self.assertAlmostEqual(aaa_value("s1"), float(Decimal(str(close)) * Decimal("0.8") * 10 * fx), delta=0.01)

        # follow-up: the decline becomes 10%; BBB's halving is kept and nothing is stacked
        self.create("AAA -10% price, BBB halved", [{"symbol": "AAA", "action": "price_change_percent", "value": "-10"}],
                    self.ctx, base_scenario_id="s1")
        _, follow_up = st.load_scenario(self.ctx.state, "s2")
        quantities = {h.symbol: h.quantity for h in follow_up.holdings}
        self.assertEqual(quantities, {"AAA": Decimal(10), "BBB": Decimal(25), "CCC": Decimal(100)})
        self.assertEqual(st.load_scenario_price_changes(self.ctx.state, "s2"), {"AAA": Decimal(-10)})
        self.assertAlmostEqual(aaa_value("s2"), float(Decimal(str(close)) * Decimal("0.9") * 10 * fx), delta=0.01)
        comparison = risk_tool("s2", self.ctx)
        total_before, total_after = comparison["before"]["total_market_value_base"], comparison["after"]["total_market_value_base"]
        self.assertAlmostEqual(comparison["total_market_value_change_base"], total_after - total_before, delta=0.02)
        self.assertEqual(self.ctx.state[st.PORTFOLIO], self.original)  # the real portfolio never moved

    def test_changing_a_different_stock_in_a_follow_up_retains_the_earlier_price_move(self) -> None:
        self.create("AAA -20%", [{"symbol": "AAA", "action": "price_change_percent", "value": "-20"}], self.ctx)
        self.create("plus CCC removed", [{"symbol": "CCC", "action": "remove"}], self.ctx, base_scenario_id="s1")
        _, portfolio = st.load_scenario(self.ctx.state, "s2")
        self.assertEqual([h.symbol for h in portfolio.holdings], ["AAA", "BBB"])
        self.assertEqual(st.load_scenario_price_changes(self.ctx.state, "s2"), {"AAA": Decimal(-20)})

    def test_scenarios_never_modify_the_real_holdings_quantities_or_average_costs(self) -> None:
        first = self.create("shock", [{"symbol": "AAA", "action": "price_change_percent", "value": "-50"},
                                      {"symbol": "BBB", "action": "set_quantity", "value": "1"}], self.ctx)
        self.create("follow-up", [{"symbol": "AAA", "action": "price_change_percent", "value": "10"}], self.ctx, base_scenario_id=first["scenario_id"])
        self.assertEqual(self.ctx.state[st.PORTFOLIO], self.original)
        real = st.load_portfolio(self.ctx.state)
        self.assertEqual(real, parse_portfolio_csv(io.StringIO(CSV)))
        self.assertEqual(real.holdings[0].average_cost_per_share, Decimal("100.00"))

    def test_real_portfolio_risk_is_identical_before_and_after_scenarios(self) -> None:
        risk_tool = tool(make_risk_tools(self.data), "get_portfolio_risk")
        before = risk_tool("", self.ctx)["report"]
        self.create("shock", [{"symbol": "AAA", "action": "price_change_percent", "value": "-50"}], self.ctx)
        risk_tool("s1", self.ctx)
        after = risk_tool("", self.ctx)["report"]
        self.assertEqual(before["holdings"], after["holdings"])
        self.assertEqual(before["portfolio_risk"], after["portfolio_risk"])

    def test_a_price_move_changes_weights_and_value_but_not_share_counts(self) -> None:
        self.create("AAA -50%", [{"symbol": "AAA", "action": "price_change_percent", "value": "-50"}], self.ctx)
        comparison = tool(make_risk_tools(self.data), "compare_scenario_risk")("s1", self.ctx)
        self.assertLess(comparison["differences_after_minus_before"]["weight_percent_by_holding"]["AAA"], 0)
        self.assertLess(comparison["total_market_value_change_base"], 0)
        after_aaa = next(h for h in comparison["after"]["holdings"] if h["symbol"] == "AAA")
        self.assertEqual(after_aaa["quantity"], "10")
        self.assertEqual(after_aaa["assumed_price_change_percent"], -50.0)
        notes = " ".join(comparison["interpretation_notes"])
        self.assertIn("instantaneous shock", notes)
        self.assertIn("weights", notes)
        self.assertIn("does not mean the portfolio has become inherently safer", notes)
        self.assertIn("SAME historical returns", notes)

    def test_only_existing_holdings_can_be_modified_and_bad_moves_are_rejected(self) -> None:
        for change in (
            {"symbol": "ZZZ", "action": "set_quantity", "value": "5"},   # adding a new holding is not supported
            {"symbol": "ZZZ", "action": "price_change_percent", "value": "5"},
            {"symbol": "AAA", "action": "price_change_percent", "value": "-100"},
            {"symbol": "AAA", "action": "price_change_percent", "value": "abc"},
        ):
            with self.subTest(change=change):
                self.assertEqual(self.create("bad", [change], self.ctx)["status"], "error")
        self.assertEqual(self.create("bad", [], self.ctx, base_scenario_id="s9")["status"], "error")

    def test_a_removed_holding_drops_its_price_move(self) -> None:
        portfolio = parse_portfolio_csv(io.StringIO(CSV))
        base = {"AAA": Decimal(-20)}
        result, shocks = apply_scenario(portfolio, [{"symbol": "AAA", "action": "remove"}], base)
        self.assertEqual(shocks, {})
        self.assertEqual([h.symbol for h in result.holdings], ["BBB", "CCC"])

    def test_session_context_lists_assumed_price_moves(self) -> None:
        self.create("AAA -20%", [{"symbol": "AAA", "action": "price_change_percent", "value": "-20"}], self.ctx)
        self.assertIn("assumed instantaneous price changes: AAA -20%", st.describe_portfolio(self.ctx.state))

    def test_manager_instructions_do_not_promise_unsupported_scenario_features(self) -> None:
        text = " ".join(manager.INSTRUCTION.split())
        self.assertIn("never offer to add new holdings", text)
        self.assertIn("base_scenario_id", text)
        self.assertIn("never use change_percent to represent a price move", text)
        self.assertIn("a lower value does not mean safer", text)


# --------------------------------------------------------------------------------------
# 11. Manager behaviour and conversational consistency

class ManagerBehaviourTests(unittest.IsolatedAsyncioTestCase):
    async def chat(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        csv = Path(self.dir.name) / "p.csv"
        csv.write_text(CSV, encoding="utf-8")
        data, *_ = make_data()
        chat = PortfolioChat(model=ScriptedLlm(), data=data)
        await chat.start(csv)
        return chat

    async def test_vague_comparison_is_delegated_over_the_whole_portfolio_not_refused(self) -> None:
        chat = await self.chat()
        result = await chat.ask("Which company is the best?")
        self.assertEqual(result.agents_consulted, ["financial_analyst"])
        call = next(c for c in result.calls if c.tool == "get_financial_analysis")
        self.assertEqual(call.args["symbols"], [])  # every holding, no need to ask the user for names

    def test_instructions_describe_criteria_based_ranking(self) -> None:
        text = " ".join(manager.INSTRUCTION.split())
        for phrase in ("depends on the criteria", "financial strength, profitability, growth, valuation and business quality",
                       "do not ask for company names", "rather than an objective fact"):
            self.assertIn(phrase, text)

    def test_a_new_session_does_not_inherit_the_previous_one(self) -> None:
        text = " ".join(manager.INSTRUCTION.split())
        self.assertIn("Each new session starts fresh", text)

    async def test_new_conversation_has_no_scenarios_or_summary_log(self) -> None:
        chat = await self.chat()
        await chat.ask("halve my AAA position")
        self.assertTrue((await chat.state())[st.SCENARIOS])
        await chat.start(Path(self.dir.name) / "p.csv")
        state = await chat.state()
        self.assertEqual(state[st.SCENARIOS], {})
        self.assertFalse(state.get(st.SUMMARY_LOG))

    async def test_in_depth_single_company_turn_appends_a_table_with_only_that_company(self) -> None:
        chat = await self.chat()
        result = await chat.ask("Tell me about AAA in-depth")
        self.assertIn("## Detailed Company Summaries", result.text)
        rows = [l for l in result.text.splitlines() if l.startswith("| ") and not l.startswith("| Company")]
        self.assertEqual(len(rows), 1)
        self.assertTrue(rows[0].startswith("| AAA"))
        self.assertNotIn("N/A", result.text)

    async def test_a_comparison_turn_shows_the_compared_companies_only(self) -> None:
        chat = await self.chat()
        result = await chat.ask("Compare AAA with its competitors")
        rows = [l.split("|")[1].strip().split(" ")[0] for l in result.text.splitlines()
                if l.startswith("| ") and not l.startswith("| Company")]
        self.assertEqual(rows, ["AAA", "PEER"])

    async def test_a_non_financial_turn_has_no_summary_table(self) -> None:
        chat = await self.chat()
        self.assertNotIn("Detailed Company Summaries", (await chat.ask("What is the portfolio volatility risk?")).text)


# --------------------------------------------------------------------------------------
# 12. Data retrieval failures and recovery

def frame(rows=5):
    index = pd.date_range("2025-01-01", periods=rows)
    return pd.DataFrame({"Close": np.linspace(10, 12, rows), "Adj Close": np.linspace(10, 12, rows)}, index=index)


class FlakyTicker:
    """Fails (empty frame or exception) a set number of times and then works."""

    def __init__(self, failures, error=None):
        self.failures, self.error, self.calls = failures, error, 0

    def history(self, *, period, interval, auto_adjust):
        self.calls += 1
        if self.calls <= self.failures:
            if self.error:
                raise self.error
            return pd.DataFrame()
        return frame()


class PriceRetrievalRecoveryTests(unittest.TestCase):
    def provider(self, ticker, attempts=3):
        self.sleeps = []
        return YahooFinanceProvider(lambda _: ticker, attempts=attempts, sleep=self.sleeps.append, retry_delay_seconds=0.5)

    def test_a_transient_empty_response_is_retried_and_recovers(self) -> None:
        ticker = FlakyTicker(failures=1)  # the ATCO-B.ST case: fails once, works on the next call
        history = self.provider(ticker).get_price_history("ATCO-B.ST")
        self.assertEqual(len(history.bars), 5)
        self.assertEqual(ticker.calls, 2)
        self.assertEqual(self.sleeps, [0.5])

    def test_a_provider_exception_is_retried_with_growing_delays(self) -> None:
        ticker = FlakyTicker(failures=2, error=ConnectionError("reset"))
        self.assertEqual(len(self.provider(ticker).get_price_history("AAA").bars), 5)
        self.assertEqual(self.sleeps, [0.5, 1.0])

    def test_persistent_empty_data_is_reported_as_missing_data_without_substitution(self) -> None:
        ticker = FlakyTicker(failures=99)
        with self.assertRaises(MarketDataUnavailable) as raised:
            self.provider(ticker).get_price_history("BAD")
        message = str(raised.exception)
        self.assertIn("3 attempt", message)
        self.assertIn("invalid, delisted or temporarily unavailable", message)
        self.assertIn("No data was substituted", message)
        self.assertEqual(ticker.calls, 3)

    def test_persistent_api_errors_are_distinguished_from_missing_data(self) -> None:
        ticker = FlakyTicker(failures=99, error=ConnectionError("timed out"))
        with self.assertRaises(MarketDataError) as raised:
            self.provider(ticker).get_price_history("AAA")
        self.assertNotIsInstance(raised.exception, MarketDataUnavailable)
        self.assertIn("temporary service problem", str(raised.exception))
        self.assertIn("ConnectionError", str(raised.exception))

    def test_programming_errors_are_not_retried(self) -> None:
        ticker = FlakyTicker(failures=99, error=ValueError("bad argument"))
        with self.assertRaises(ValueError):
            self.provider(ticker).get_price_history("AAA")
        self.assertEqual(ticker.calls, 1)

    def test_fx_history_also_recovers(self) -> None:
        ticker = FlakyTicker(failures=1)
        self.assertEqual(len(self.provider(ticker).get_fx_rate_history("USD", "EUR").bars), 5)


class ServiceRecoveryTests(unittest.TestCase):
    def test_a_failed_fundamentals_lookup_is_retried_once_and_failures_are_not_cached(self) -> None:
        data, _, fundamentals, _ = make_data()
        original = fundamentals.get_company_fundamentals
        state = {"calls": 0}

        def flaky(symbol):
            state["calls"] += 1
            if state["calls"] == 1:
                raise FundamentalsUnavailable("temporary")
            return original(symbol)

        fundamentals.get_company_fundamentals = flaky
        result = data.get_fundamentals("c1", "AAA")
        self.assertEqual(result.value.provider_symbol, "AAA")
        self.assertEqual(state["calls"], 2)

    def test_two_failures_are_raised_and_a_later_call_can_still_succeed(self) -> None:
        data, _, fundamentals, _ = make_data()
        fundamentals.unavailable.add("AAA")
        with self.assertRaises(FundamentalsUnavailable):
            data.get_fundamentals("c1", "AAA")
        fundamentals.unavailable.clear()
        self.assertFalse(data.get_fundamentals("c1", "AAA").from_cache)

    def test_news_lookup_is_retried_too(self) -> None:
        data, _, _, news_provider = make_data()
        original = news_provider.get_company_news
        calls = {"n": 0}

        def flaky(symbol):
            calls["n"] += 1
            if calls["n"] == 1:
                from portfolio_analyzer.data.news import NewsUnavailable
                raise NewsUnavailable("feed hiccup")
            return original(symbol)

        news_provider.get_company_news = flaky
        self.assertEqual(data.get_news("c1", "AAA").value.provider_symbol, "AAA")

    def test_unavailable_prices_say_what_is_incomplete_and_that_a_retry_may_help(self) -> None:
        data, prices, *_ = make_data()
        original = prices.get_price_history

        def failing(symbol, **kwargs):
            if symbol == "BBB.ST":
                raise MarketDataUnavailable("no data after retries")
            return original(symbol, **kwargs)

        prices.get_price_history = failing
        ctx = context()
        result = tool(make_risk_tools(data), "get_portfolio_risk")("", ctx)
        self.assertEqual(result["status"], "error")
        self.assertIn("BBB.ST", result["message"])
        self.assertIn("no data after retries", result["message"])
        self.assertIn("no data was substituted", result["message"])
        self.assertIn("retry the request once", result["message"])
        prices.get_price_history = original  # the failure is not cached: the next call recovers
        self.assertEqual(tool(make_risk_tools(data), "get_portfolio_risk")("", ctx)["status"], "ok")

    def test_instructions_tell_agents_to_retry_before_giving_up(self) -> None:
        self.assertIn("refresh_market_data and retry that specialist once", " ".join(manager.INSTRUCTION.split()))
        self.assertIn("do not conclude that risk analysis is impossible from one failure", " ".join(risk.INSTRUCTION.split()))


if __name__ == "__main__":
    unittest.main()
