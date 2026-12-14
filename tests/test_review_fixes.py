"""Regression tests for the live-test review: net income attribution (Essity), JPMorgan CET1 and
regulatory requirements, official-source research and news materiality. Everything runs offline."""

import asyncio
import sys
import unittest
from datetime import date, datetime, timezone
from unittest import mock

from portfolio_analyzer.agents import financial, news
from portfolio_analyzer.data.news import CompanyNews, NewsArticle
from portfolio_analyzer.data.research import (
    Page, Passage, ResearchError, SearchHit, Source, WebClient, assess_evidence, build_queries,
    classify_source, select_passages,
)
from portfolio_analyzer.tools import state as st
from portfolio_analyzer.tools.financial_tools import make_financial_tools
from portfolio_analyzer.tools.news_tools import classify_article, make_news_tools, serialize_news

from fakes import NOW, FakeResearch, ScriptedLlm, make_data
from test_improvements import analyse, statements
from test_tools import context, tool


# --------------------------------------------------------------------------------------
# 1. Essity: what is inside "minority / discontinued / other"?

BASE = {"Total Revenue": 1000.0, "Operating Income": 100.0, "Pretax Income": 100.0, "Tax Provision": 20.0}


def bridge(prior: dict, current: dict) -> dict:
    return analyse(statements({**BASE, **prior}, {**BASE, **current})).profit_bridge["comparisons"][0]


def contributions(comparison: dict) -> dict[str, str]:
    return {a["item"]: a["contribution_to_net_income_change"] for a in comparison["net_income_change_attribution"]}


class NetIncomeAttributionTests(unittest.TestCase):
    def test_a_decline_in_minority_share_is_identified_as_non_controlling_interests(self) -> None:
        c = bridge(
            {"Net Income": 70.0, "Net Income Including Noncontrolling Interests": 80.0, "Net Income Discontinuous Operations": 0.0},
            {"Net Income": 40.0, "Net Income Including Noncontrolling Interests": 80.0, "Net Income Discontinuous Operations": 0.0},
        )
        parts = contributions(c)
        self.assertEqual(parts["non_controlling_interests"], "-USD 120")
        self.assertEqual(parts["other_below_tax"], "USD 0")
        self.assertEqual(c["origin_of_net_income_change"], "mainly_below_tax")
        self.assertTrue(any("Consolidated net income" in f for f in c["findings"]))

    def test_discontinued_operations_are_split_out_when_reported(self) -> None:
        c = bridge(
            {"Net Income": 80.0, "Net Income Including Noncontrolling Interests": 80.0, "Net Income Discontinuous Operations": 0.0},
            {"Net Income": 30.0, "Net Income Including Noncontrolling Interests": 30.0, "Net Income Discontinuous Operations": -50.0},
        )
        parts = contributions(c)
        self.assertEqual(parts["discontinued_operations"], "-USD 200")
        self.assertEqual(parts["non_controlling_interests"], "USD 0")

    def test_the_attribution_still_adds_up_to_the_net_income_change(self) -> None:
        c = bridge(
            {"Net Income": 70.0, "Net Income Including Noncontrolling Interests": 80.0, "Net Income Discontinuous Operations": 0.0},
            {"Net Income": 20.0, "Net Income Including Noncontrolling Interests": 60.0, "Net Income Discontinuous Operations": -10.0},
        )
        total = sum(float(v.replace("USD ", "").replace("-USD ", "-")) for v in contributions(c).values())
        self.assertAlmostEqual(total, (20.0 - 70.0) * 4)

    def test_an_unseparated_residual_warns_not_to_call_it_one_off(self) -> None:
        c = bridge({"Net Income": 80.0}, {"Net Income": 40.0})
        self.assertEqual(contributions(c)["other_below_tax"], "-USD 160")
        self.assertEqual(c["origin_of_net_income_change"], "mainly_below_tax")
        self.assertTrue(any("rather than calling it one-off" in limit for limit in c["limitations"]))

    def test_an_operating_driven_decline_has_operating_origin(self) -> None:
        c = bridge({"Net Income": 80.0}, {"Operating Income": 60.0, "Pretax Income": 60.0, "Tax Provision": 12.0, "Net Income": 48.0})
        self.assertEqual(c["origin_of_net_income_change"], "mainly_operating_income")

    def test_the_instruction_forbids_calling_below_tax_items_one_off_without_checking(self) -> None:
        text = " ".join(financial.INSTRUCTION.split())
        self.assertIn("never label below-tax items", text)
        self.assertIn("checking the company's report", text)


# --------------------------------------------------------------------------------------
# 2. Regulator sources & passage coverage

SUPPLEMENT = (
    "JPM reported a Common Equity Tier 1 (CET1) capital ratio of 15.7% under the Standardized approach at September 30, 2026. "
    "The CET1 capital ratio was above the regulatory requirement. "
    "The CET1 ratio rose from the prior quarter. The CET1 ratio benefited from earnings. "
    "Capital markets activity was strong in the quarter and revenue rose across the franchise. "
    "Net income was higher and expenses were stable over the period under review. "
    "Under the Federal Reserve's rules the stress capital buffer requirement is 3.3% and the G-SIB surcharge is 4.5%. "
    "The capital conservation buffer of 2.5% is replaced by the stress capital buffer under the Standardized approach. "
)


class CapitalResearchTests(unittest.TestCase):
    def test_every_candidate_cause_gets_its_own_passage_even_when_one_topic_dominates(self) -> None:
        found = select_passages(SUPPLEMENT + "\n", "CET1 capital requirements", ["CET1 ratio", "stress capital buffer", "G-SIB surcharge"])
        covered = {c for _, _, matched in found for c in matched}
        self.assertEqual(covered, {"CET1 ratio", "stress capital buffer", "G-SIB surcharge"})

    def test_regulator_publications_are_official_sources(self) -> None:
        self.assertEqual(classify_source("https://www.federalreserve.gov/x.htm", "SCB", "jpmorganchase.com"), (1, "regulator publication"))
        self.assertEqual(classify_source("https://www.federalreserve.gov.evil.net/x", "SCB", "jpmorganchase.com")[0], 3)

    def test_a_missing_search_package_is_a_reported_search_failure_not_a_crash(self) -> None:
        with mock.patch.dict(sys.modules, {"ddgs": None}):
            with self.assertRaises(ResearchError) as caught:
                WebClient().search("anything")
        self.assertIn("ddgs", str(caught.exception))


# --------------------------------------------------------------------------------------
# 3. Research evidence and source handling

NEWS_URL = "https://news.example/peer-export"
REPORT_URL = "https://www.peer.com/investors/annual-report-2025"
CLAIM = "PEER Inc revenue fell in the year due to export restrictions on shipments to China. "


def source(tier: int, url: str, text: str = CLAIM) -> Source:
    s = Source("S1", url, "t", tier, "k", None, NOW)
    s.passages = [Passage("S1.1", text, True, ["export restrictions"])]
    return s


class SourceHierarchyTests(unittest.TestCase):
    def test_news_only_evidence_is_flagged_as_having_no_official_source(self) -> None:
        result = assess_evidence([source(3, NEWS_URL)], ["export restrictions"], "export restrictions")
        self.assertFalse(result["official_source_retrieved"])
        self.assertEqual(result["official_source_urls"], [])
        self.assertEqual(result["source_mix"]["news or analysis"], 1)

    def test_official_sources_are_listed_with_their_urls(self) -> None:
        result = assess_evidence([source(1, REPORT_URL), source(3, NEWS_URL)], ["export restrictions"], "export restrictions")
        self.assertTrue(result["official_source_retrieved"])
        self.assertEqual(result["official_source_urls"], [REPORT_URL])

    def test_general_questions_search_official_sources_before_news(self) -> None:
        queries = build_queries("PEER Inc", "peer.com", "net income decline", "full year 2025")
        self.assertIn("site:peer.com", queries[0])
        self.assertIn("annual report", queries[1])
        self.assertNotIn("annual report", queries[-1])  # the general (news) search comes last
        self.assertLessEqual(len(queries), 8)

    def research(self, pages: dict, name_ticker=("PEER", "PEER"), **kwargs):
        hits = [SearchHit("hit", url) for url in pages]
        data, *_ = make_data(research_client=FakeResearch(hits, pages))
        ctx = context()
        tools = make_news_tools(data)
        result = asyncio.run(tool(tools, "research_company_development")(
            *name_ticker, "export restrictions", ctx, ["export restrictions"], "full year 2025", **kwargs))
        return result, ctx

    def test_a_company_outside_the_portfolio_can_be_researched_against_its_official_report(self) -> None:
        pages = {
            REPORT_URL: Page(REPORT_URL, "PEER Inc annual report 2025", CLAIM * 2, date(2026, 2, 1), NOW),
            NEWS_URL: Page(NEWS_URL, "PEER hit by export curbs", ("Shares slid on Tuesday after the update. Analysts said PEER Inc results were hurt because of export restrictions "
                                                      "affecting shipments to China. ") * 2, date(2026, 2, 3), NOW),
        }
        result, ctx = self.research(pages)
        self.assertEqual(result["status"], "ok")
        self.assertFalse(result["portfolio_holding"])
        assessment = result["evidence_assessment"]
        self.assertTrue(assessment["official_source_retrieved"])
        self.assertEqual(assessment["official_source_urls"], [REPORT_URL])
        self.assertEqual(assessment["cause_support"]["export restrictions"]["max_supported_label"], "confirmed")
        self.assertEqual(st.unverified_links(f"see {REPORT_URL} and {NEWS_URL}", ctx.state), [])
        self.assertEqual(st.unverified_links("see https://made-up.example/x", ctx.state), ["https://made-up.example/x"])

    def test_news_only_research_cannot_confirm_a_cause_and_says_so(self) -> None:
        pages = {NEWS_URL: Page(NEWS_URL, "PEER hit by export curbs", CLAIM * 2, date(2026, 2, 3), NOW)}
        result, ctx = self.research(pages)
        self.assertFalse(result["evidence_assessment"]["official_source_retrieved"])
        self.assertEqual(result["evidence_assessment"]["cause_support"]["export restrictions"]["max_supported_label"], "plausible")
        self.assertIn("no official filing", result["guidance"])
        self.assertIn("Nothing can be CONFIRMED", result["guidance"])
        section = st.research_section("", ctx.state, 0)
        self.assertIn("no official filing, report or release was inspected", section)

    def test_a_ticker_that_belongs_to_another_company_is_refused(self) -> None:
        result, _ = self.research({}, name_ticker=("Nvidia", "PEER"))
        self.assertEqual(result["status"], "error")
        self.assertIn("probably the wrong ticker", result["message"])

    def test_the_news_analyst_instruction_requires_official_verification_and_claim_labels(self) -> None:
        text = " ".join(news.INSTRUCTION.split())
        for phrase in ("research_company_development", "secondary", "Never present a plausible explanation as an established cause",
                       "which source supports which claim"):
            self.assertIn(phrase, text)
        overview = news.create_news_analyst(ScriptedLlm(), make_data()[0], overview=True)
        self.assertEqual({t.__name__ for t in overview.tools}, {"get_company_news"})

    def test_the_financial_instruction_sets_a_source_hierarchy(self) -> None:
        text = " ".join(financial.INSTRUCTION.split())
        for phrase in ("Source hierarchy", "UNVERIFIED HYPOTHESIS", "no official report or release was retrieved", "verified URLs"):
            self.assertIn(phrase, text)


# --------------------------------------------------------------------------------------
# 4. News materiality

def article(article_id: str, title: str, summary: str | None = None, hour: int = 12) -> NewsArticle:
    return NewsArticle(article_id, "AAA", title, summary, "Wire", datetime(2026, 1, 10, hour, tzinfo=timezone.utc),
                       f"https://news.example/{article_id}")


class NewsMaterialityTests(unittest.TestCase):
    def test_routine_announcements_are_flagged_low_priority(self) -> None:
        for title in ("Acme appoints new head of sustainability", "Acme to present at investor conference",
                      "Acme wins industry award", "Acme joins quantum computing pilot collaboration"):
            with self.subTest(title):
                hint = classify_article(title, None)
                self.assertEqual(hint["category"], "routine_announcement", hint)
                self.assertTrue(hint["low_priority"])

    def test_a_leadership_change_is_not_dismissed_as_routine(self) -> None:
        hint = classify_article("Acme appoints new CEO", None)
        self.assertEqual(hint["category"], "news")
        self.assertFalse(hint["low_priority"])

    def test_analyst_commentary_and_speculation_are_tagged(self) -> None:
        opinion = classify_article("Analyst raises price target on Acme", None)
        self.assertEqual(opinion, {"category": "analyst_opinion", "low_priority": True})
        rumour = classify_article("Acme reportedly in talks to acquire rival", None)
        self.assertEqual(rumour, {"category": "speculative", "low_priority": False})

    def test_articles_are_ordered_news_first_then_speculative_then_low_priority(self) -> None:
        company = CompanyNews("AAA", (
            article("a1", "Acme to present at investor conference", hour=15),
            article("a2", "Analyst raises price target on Acme", hour=14),
            article("a3", "Acme cuts full-year guidance after weak quarter", hour=9),
            article("a4", "Acme faces antitrust lawsuit", hour=11),
            article("a5", "Acme reportedly in talks to acquire rival", hour=13),
        ), "fake", NOW, 30)
        result = serialize_news(company)
        self.assertEqual([a["article_id"] for a in result["articles"]], ["a4", "a3", "a5", "a1", "a2"])
        self.assertNotIn("note", result)

    def test_when_all_items_are_low_priority_the_result_says_so(self) -> None:
        result = serialize_news(CompanyNews("AAA", (article("a1", "Acme wins industry award"),), "fake", NOW, 30))
        self.assertIn("routine announcements", result["note"])

    def test_the_instruction_asks_for_impact_channels_and_directional_labels(self) -> None:
        text = " ".join(news.INSTRUCTION.split())
        for phrase in ("revenue, margins, competition", "POSITIVE, NEGATIVE or UNCERTAIN", "Ordinary corporate announcements"):
            self.assertIn(phrase, text)


if __name__ == "__main__":
    unittest.main()
