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
    def test_a_decline_in_minority_share_is_identified_as_non_controlling_interests_not_one_off(self) -> None:
        # consolidated profit is unchanged; profit attributable to shareholders falls because minorities take more
        c = bridge(
            {"Net Income": 70.0, "Net Income Including Noncontrolling Interests": 80.0, "Net Income Discontinuous Operations": 0.0},
            {"Net Income": 40.0, "Net Income Including Noncontrolling Interests": 80.0, "Net Income Discontinuous Operations": 0.0},
        )
        parts = contributions(c)
        self.assertEqual(parts["non_controlling_interests"], "-USD 120")
        self.assertEqual(parts["other_not_identified"], "USD 0")
        self.assertNotIn("minority_discontinued_and_other", parts)
        self.assertEqual(c["origin_of_net_income_change"], "mainly_minority_discontinued_or_other")
        meaning = {a["item"]: a.get("what_it_is", "") for a in c["net_income_change_attribution"]}
        self.assertIn("Not a one-off", meaning["non_controlling_interests"])

    def test_consolidated_and_attributable_net_income_are_reported_separately(self) -> None:
        c = bridge(
            {"Net Income": 70.0, "Net Income Including Noncontrolling Interests": 80.0},
            {"Net Income": 40.0, "Net Income Including Noncontrolling Interests": 80.0},
        )
        both = c["consolidated_vs_attributable"]
        self.assertEqual(both["consolidated_net_income_including_non_controlling_interests"]["change"], "USD 0")
        self.assertEqual(both["attributable_to_shareholders"]["change"], "-USD 120")
        self.assertEqual(both["attributable_to_shareholders"]["line"], "Net Income")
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

    def test_an_unseparated_residual_is_labelled_unidentified_and_sends_the_analyst_to_the_report(self) -> None:
        c = bridge({"Net Income": 80.0}, {"Net Income": 40.0})
        self.assertIn("minority_discontinued_and_other", contributions(c))
        meaning = {a["item"]: a.get("what_it_is", "") for a in c["net_income_change_attribution"]}
        self.assertIn("UNIDENTIFIED", meaning["minority_discontinued_and_other"])
        self.assertIn("must not be called one-off", meaning["minority_discontinued_and_other"])
        self.assertTrue(c["report_check_needed"])
        self.assertTrue(any("not evidence of one-off" in limit for limit in c["limitations"]))
        self.assertTrue(any("annual report" in f for f in c["findings"]))

    def test_an_operating_driven_decline_needs_no_report_check(self) -> None:
        c = bridge({"Net Income": 80.0}, {"Operating Income": 60.0, "Pretax Income": 60.0, "Tax Provision": 12.0, "Net Income": 48.0})
        self.assertFalse(c["report_check_needed"])
        self.assertEqual(c["origin_of_net_income_change"], "mainly_operating_income")

    def test_the_instruction_requires_the_annual_report_and_forbids_calling_it_one_off(self) -> None:
        text = " ".join(financial.INSTRUCTION.split())
        for phrase in ("NOT one-off", "consolidated net income and profit attributable to shareholders", "annual report",
                       "could not be established", "Never call such an amount a one-off"):
            self.assertIn(phrase, text)


# --------------------------------------------------------------------------------------
# 2. JPMorgan CET1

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
        text = (SUPPLEMENT + "\n") * 1
        found = select_passages(text, "CET1 capital requirements", ["CET1 ratio", "stress capital buffer", "G-SIB surcharge"])
        covered = {c for _, _, matched in found for c in matched}
        self.assertEqual(covered, {"CET1 ratio", "stress capital buffer", "G-SIB surcharge"})

    def test_capital_topics_search_the_company_sec_and_regulator_sources_first(self) -> None:
        queries = build_queries("JPMorgan Chase & Co.", "jpmorganchase.com", "common equity Tier 1 capital ratio", "Q3 2026", ["CET1 ratio"])
        self.assertTrue(queries[0].endswith("site:jpmorganchase.com"))
        self.assertTrue(any("site:sec.gov" in q for q in queries))
        self.assertTrue(any("stress capital buffer" in q and "Federal Reserve" in q for q in queries))
        self.assertLessEqual(len(queries), 8)

    def test_regulator_publications_are_official_sources(self) -> None:
        self.assertEqual(classify_source("https://www.federalreserve.gov/x.htm", "SCB", "jpmorganchase.com"), (1, "regulator publication"))
        self.assertEqual(classify_source("https://www.federalreserve.gov.evil.net/x", "SCB", "jpmorganchase.com")[0], 3)

    def test_a_missing_search_package_is_a_reported_search_failure_not_a_crash(self) -> None:
        with mock.patch.dict(sys.modules, {"ddgs": None}):
            with self.assertRaises(ResearchError) as caught:
                WebClient().search("anything")
        self.assertIn("ddgs", str(caught.exception))


class BankCapitalAssessmentTests(unittest.TestCase):
    url = "https://www.aaa.com/investors/q3-2026-financial-supplement"
    reg_url = "https://www.federalreserve.gov/scb-2026.htm"

    def retrieved(self):
        pages = {
            self.url: Page(self.url, "AAA Q3 2026 financial supplement", SUPPLEMENT.replace("JPM", "AAA"), date(2026, 10, 14), NOW),
        }
        data, *_ = make_data(research_client=FakeResearch([SearchHit("supplement", self.url)], pages))
        ctx = context()
        tools = make_financial_tools(data)
        asyncio.run(tool(tools, "research_financial_development")(
            "AAA", "CET1 capital requirements", ["CET1 ratio", "stress capital buffer", "G-SIB surcharge"], ctx, "Q3 2026"))
        return tools, ctx

    def assess(self, tools, ctx, **overrides):
        args = dict(symbol="AAA", cet1_ratio_percent=15.7, cet1_period="Q3 2026 (30 Sep 2026)", cet1_source_url=self.url,
                    minimum_cet1_percent=4.5, requirement_period="Q3 2026", requirement_source_url=self.url,
                    tool_context=ctx, stress_capital_buffer_percent=3.3, gsib_surcharge_percent=4.5,
                    countercyclical_buffer_percent=0.0, approach="Standardized")
        args.update(overrides)
        return tool(tools, "assess_bank_capital")(**args)

    def test_the_standardized_requirement_does_not_double_count_the_conservation_buffer(self) -> None:
        tools, ctx = self.retrieved()
        result = self.assess(tools, ctx, capital_conservation_buffer_percent=2.5)
        self.assertEqual(result["total_requirement_percent"], 12.3)
        self.assertEqual(result["capital_buffer_percentage_points"], 3.4)
        self.assertIn("capital_conservation_buffer", result["excluded_components"])
        self.assertTrue(result["requirement_complete"])
        self.assertTrue(result["requirement_is_bank_specific"])
        self.assertEqual(result["warnings"], [])

    def test_the_advanced_approach_uses_the_conservation_buffer_instead_of_the_stress_buffer(self) -> None:
        tools, ctx = self.retrieved()
        result = self.assess(tools, ctx, approach="Advanced", capital_conservation_buffer_percent=2.5)
        self.assertEqual(result["total_requirement_percent"], 11.5)  # 4.5 + 2.5 + 4.5
        self.assertIn("stress_capital_buffer", result["excluded_components"])

    def test_both_buffers_without_a_stated_approach_are_refused_rather_than_added(self) -> None:
        tools, ctx = self.retrieved()
        result = self.assess(tools, ctx, approach="", capital_conservation_buffer_percent=2.5)
        self.assertEqual(result["status"], "error")
        self.assertIn("alternatives", result["message"])

    def test_a_figure_that_no_retrieved_passage_states_is_flagged_as_unverified(self) -> None:
        tools, ctx = self.retrieved()
        result = self.assess(tools, ctx, cet1_ratio_percent=16.9)
        self.assertEqual(result["figure_checks"]["cet1_ratio"], "figure NOT found in the retrieved passages of the cited source")
        self.assertTrue(any("cet1_ratio=16.9" in w and "Do not present it as confirmed" in w for w in result["warnings"]))
        self.assertTrue(all(v.startswith("figure found") for k, v in result["figure_checks"].items() if k != "cet1_ratio"))

    def test_a_requirement_source_that_was_never_retrieved_leaves_its_figures_unchecked(self) -> None:
        tools, ctx = self.retrieved()
        result = self.assess(tools, ctx, requirement_source_url=self.reg_url, cet1_source_url=self.reg_url)
        self.assertFalse(result["sources"]["requirement"]["retrieved_by_research"])
        self.assertEqual(result["figure_checks"]["cet1_ratio"], "cited source not retrieved: figure unchecked")

    def test_only_general_minimums_never_pass_for_the_actual_requirement(self) -> None:
        tools, ctx = self.retrieved()
        result = self.assess(tools, ctx, stress_capital_buffer_percent=None, gsib_surcharge_percent=None,
                             countercyclical_buffer_percent=None, approach="")
        self.assertFalse(result["requirement_complete"])
        self.assertFalse(result["requirement_is_bank_specific"])
        self.assertTrue(any("EXCLUDES them" in w for w in result["warnings"]))
        self.assertIn("stress_capital_buffer_or_capital_conservation_buffer", " ".join(result["warnings"]))
        self.assertIn("general Basel III", " ".join(result["notes"]))
        self.assertEqual(result["buffer_over_minimum_only_percentage_points"], 11.2)

    def test_the_reporting_date_of_the_ratio_is_required(self) -> None:
        tools, ctx = self.retrieved()
        self.assertEqual(self.assess(tools, ctx, cet1_period=" ")["status"], "error")

    def test_the_instruction_describes_the_two_step_official_source_workflow(self) -> None:
        text = " ".join(financial.INSTRUCTION.split())
        for phrase in ("two research_financial_development calls", "stress capital buffer replaces", "bank-specific requirement",
                       "upper bound", "never fill it from memory"):
            self.assertIn(phrase, text)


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
    def test_ordinary_announcements_are_not_presented_as_material(self) -> None:
        for title in ("Acme appoints new head of sustainability", "Acme to present at investor conference",
                      "Acme wins industry award", "Acme joins quantum computing pilot collaboration",
                      "Acme launches new product line"):
            with self.subTest(title):
                hint = classify_article(title, None)
                self.assertEqual(hint["materiality_hint"], "low", hint)
                self.assertLess(hint["materiality_score"], 20)

    def test_a_leadership_change_is_not_dismissed_as_routine(self) -> None:
        self.assertFalse(classify_article("Acme appoints new CEO", None)["ordinary_announcement"])

    def test_bank_is_not_mistaken_for_a_ban(self) -> None:
        hint = classify_article("Bank of Acme opens new branch in Ohio", None)
        self.assertEqual(hint["topic_hint"], "general")
        self.assertEqual(hint["materiality_hint"], "low")

    def test_credible_impacts_on_each_channel_score_as_likely_material(self) -> None:
        cases = {
            "Acme cuts full-year guidance after weak quarter": "revenue",
            "Acme faces antitrust lawsuit from regulators": "regulation",
            "Acme announces acquisition of rival for $2 billion": "capital allocation",
            "Acme issues profit warning as costs climb": "financial risk",
            "Acme takes impairment charge on its European plant": "margins",
        }
        for title, channel in cases.items():
            with self.subTest(title):
                hint = classify_article(title, None)
                self.assertEqual(hint["materiality_hint"], "likely_material", hint)
                self.assertIn(channel, hint["impact_channels"])

    def test_positive_negative_and_uncertain_implications_are_distinguished(self) -> None:
        self.assertEqual(classify_article("Acme raises full-year guidance", None)["implication_hint"], "positive")
        self.assertEqual(classify_article("Acme cuts full-year guidance", None)["implication_hint"], "negative")
        self.assertEqual(classify_article("Acme reportedly in talks to acquire rival", None)["implication_hint"], "uncertain")
        self.assertEqual(classify_article("Acme raises guidance but warns of margin pressure", None)["implication_hint"], "uncertain")
        self.assertEqual(classify_article("Acme announces acquisition of rival", None)["implication_hint"], "uncertain")

    def test_quantified_items_outrank_unquantified_ones_and_speculation_ranks_lower(self) -> None:
        sized = classify_article("Acme signs contract worth $3 billion", None)["materiality_score"]
        unsized = classify_article("Acme signs contract", None)["materiality_score"]
        self.assertGreater(sized, unsized)
        confirmed = classify_article("Acme announces acquisition of rival", None)["materiality_score"]
        rumoured = classify_article("Acme reportedly in talks to acquire rival", None)["materiality_score"]
        self.assertGreater(confirmed, rumoured)

    def test_analyst_commentary_scores_lowest(self) -> None:
        hint = classify_article("Analyst raises price target on Acme", None)
        self.assertEqual(hint["materiality_score"], 0)
        self.assertEqual(hint["implication_hint"], "uncertain")

    def test_articles_are_ranked_by_materiality_not_provider_order(self) -> None:
        company = CompanyNews("AAA", (
            article("a1", "Acme to present at investor conference", hour=15),
            article("a2", "Analyst raises price target on Acme", hour=14),
            article("a3", "Acme cuts full-year guidance after weak quarter", hour=9),
            article("a4", "Acme faces antitrust lawsuit", hour=11),
        ), "fake", NOW, 30)
        result = serialize_news(company)
        self.assertEqual([a["article_id"] for a in result["articles"]], ["a4", "a3", "a1", "a2"])  # equal scores: newer first
        self.assertEqual([a["materiality_rank"] for a in result["articles"]], [1, 2, 3, 4])
        self.assertEqual(result["likely_material_article_ids"], ["a4", "a3"])

    def test_when_nothing_is_material_the_result_says_so(self) -> None:
        result = serialize_news(CompanyNews("AAA", (article("a1", "Acme wins industry award"),), "fake", NOW, 30))
        self.assertEqual(result["likely_material_article_ids"], [])
        self.assertIn("no material news was found", result["ranking_note"])

    def test_the_instruction_asks_for_impact_channels_and_directional_labels(self) -> None:
        text = " ".join(news.INSTRUCTION.split())
        for phrase in ("revenue, margins, competition", "POSITIVE, NEGATIVE or UNCERTAIN", "Ordinary corporate announcements"):
            self.assertIn(phrase, text)


if __name__ == "__main__":
    unittest.main()
