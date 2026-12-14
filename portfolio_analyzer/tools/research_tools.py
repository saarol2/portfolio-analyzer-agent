"""Shared company-identity verification and web evidence research helpers used by
both the Financial Analyst and the News Analyst."""

import asyncio
from datetime import datetime, timezone
import re
import time
from typing import Sequence

from ..data.fundamentals import CompanyFundamentals, FundamentalsError
from ..data.research import (
    Evidence,
    gather_evidence,
    inspection_problems,
    normalize_period,
    reuse_corpus_evidence,
    serialize_evidence,
    supporting_sources,
)
from ..data.service import MarketDataService, Retrieved
from . import state as st

MAX_CAUSES = 8
YAHOO_SYMBOL_PATTERN = re.compile(r"[A-Z0-9^=][A-Z0-9.^=-]{0,14}\Z")
_LEGAL_WORDS = {
    "inc", "corp", "corporation", "co", "company", "ltd", "limited", "plc", "ab", "ag", "sa", "nv",
    "se", "oyj", "asa", "group", "holding", "holdings", "the", "and", "class", "ser",
}


def name_matches(stated: str, actual: str | None) -> bool:
    """Does the company a ticker resolved to plausibly match the name the analyst intended?"""
    def words(text: str) -> set[str]:
        return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) >= 3 and w not in _LEGAL_WORDS}

    return bool(words(stated) & words(actual or ""))


def verify_company_ticker(
    data: MarketDataService,
    state,
    *,
    ticker: str,
    company_name: str,
    require_profile: bool = True,
) -> tuple[str | None, CompanyFundamentals | None, str | None, str | None]:
    """Validate a ticker and check its Yahoo profile against ``company_name``.

    Returns ``(symbol, profile, error_message, identity_note)``.
    """
    symbol = (st.holding_ticker(state, ticker) or ticker).strip().upper()
    if not YAHOO_SYMBOL_PATTERN.fullmatch(symbol):
        return None, None, f"{ticker!r} is not a valid Yahoo Finance ticker.", None
    profile: CompanyFundamentals | None = None
    identity_note: str | None = None
    try:
        profile = data.get_fundamentals(state[st.CONVERSATION_ID], symbol).value
    except FundamentalsError as error:
        if require_profile:
            return None, None, f"The company behind {symbol} could not be verified ({error}).", None
        identity_note = (
            f"The company behind {symbol} could not be verified ({error}); say the identity is unverified."
        )
    if profile and profile.company_name is not None and not name_matches(company_name, profile.company_name):
        return (
            None,
            None,
            f"{symbol} resolves to {profile.company_name!r}, not {company_name!r}; probably the wrong ticker. "
            "Retry once with the corrected ticker.",
            None,
        )
    return symbol, profile, None, identity_note


def _research_status_and_guidance(
    ev: Evidence, assessment: dict[str, object], exhausted_reason: str | None, has_uninspected: bool
) -> tuple[str, str]:
    strength = assessment["strength"]
    if exhausted_reason:
        status = "budget_exhausted"
        guidance = (
            f"Research budget reached ({exhausted_reason}). Do NOT call the research tool again for this topic. "
            "Continue with the evidence already retrieved; treat uninvestigated causes as UNVERIFIED HYPOTHESIS "
            "(never confirmed and never disproven)."
        )
    elif ev.timed_out:
        status = "partial_timeout" if strength != "none" else "timeout"
        guidance = (
            "Research reached its per-task time budget and returned partial results. Do NOT retry the same topic. "
            "Use only the retrieved passages above (with exact citations and evidence labels), note which sources could "
            "not be inspected in time, and treat uninvestigated causes as UNVERIFIED HYPOTHESIS (never confirmed, never disproven)."
        )
    elif strength == "none":
        status = "no_evidence_found"
        guidance = (
            "No relevant source text was retrieved: state clearly that the cause could not be verified and label it "
            "UNVERIFIED HYPOTHESIS. Do NOT present any candidate cause or background assumption as an established cause."
        )
    elif not assessment["official_source_retrieved"]:
        status = "ok"
        guidance = (
            "Only news or analysis was retrieved; no official filing, report or release. Nothing can be CONFIRMED from this: "
            "say that no official source was found, label causes at most INTERPRETATION (never CONFIRMED), and cite only the citations above."
        )
    else:
        status = "ok"
        guidance = (
            "Cite only the citations above, each beside the claim it supports. Label each claim CONFIRMED (only when an official "
            "source explicitly links the cause to this figure/change and period), INTERPRETATION (consistent with evidence), "
            "or UNVERIFIED HYPOTHESIS. Do not claim a cause no passage supports."
        )
    if has_uninspected:
        guidance += (
            " Some official sources were found but NOT (fully) inspected (see official_sources_not_inspected): name them and the "
            "reason, and do not describe their content."
        )
    return status, guidance


async def research_company(
    data: MarketDataService,
    state,
    *,
    ticker: str,
    name: str,
    domain: str | None,
    topic: str,
    causes: Sequence[str],
    period: str,
) -> dict:
    """Retrieve and assess web evidence for one company (holding or not).

    Deduplicates overlapping topics for the same company and reporting period, reuses already-fetched
    documents and query results across topics, enforces per-task and per-turn research budgets, and
    records timing and retrieved URLs in session state.
    """
    conversation_id = state[st.CONVERSATION_ID]
    period_key = normalize_period(period)
    research_cache = data.get_research_cache(conversation_id)
    budget = data.get_research_budget()
    started = time.perf_counter()

    def _cached_result(ev: Evidence) -> Retrieved[Evidence]:
        return Retrieved(value=ev, fetched_at=datetime.now(timezone.utc), from_cache=True, age_minutes=0.0)

    def run_sync() -> tuple[Retrieved[Evidence], str | None]:
        with research_cache.topic_lock(ticker, period_key):
            corpus = research_cache.get_corpus(ticker, period_key)
            # 1. Exact or semantically overlapping topic already researched for this company & period.
            overlap = research_cache.find_overlapping_topic(ticker, period_key, topic, causes)
            if overlap is not None:
                retargeted = reuse_corpus_evidence(
                    corpus, company=name, topic=topic, causes=causes, require_official=False
                )
                ev = retargeted if retargeted is not None else Evidence(
                    topic=topic,
                    sources=list(overlap.evidence.sources),
                    queries=list(overlap.evidence.queries),
                    failed=list(overlap.evidence.failed),
                    searches_failed=list(overlap.evidence.searches_failed),
                    not_attempted=list(overlap.evidence.not_attempted),
                    followed_links=list(overlap.evidence.followed_links),
                    warnings=list(overlap.evidence.warnings),
                    timed_out=overlap.evidence.timed_out,
                    partial=overlap.evidence.partial,
                    reused_from_cache=True,
                    stats={
                        "docs_reused": len(overlap.evidence.sources),
                        "docs_inspected": len(overlap.evidence.sources),
                        "topic_cache_hit": True,
                    },
                )
                return _cached_result(ev), None

            # 2. Reuse already-fetched official documents for this company & period if they answer the new topic.
            if corpus:
                reused_official = reuse_corpus_evidence(
                    corpus, company=name, topic=topic, causes=causes, require_official=True
                )
                if reused_official is not None:
                    research_cache.record_completed_topic(ticker, period_key, topic, causes, reused_official)
                    return _cached_result(reused_official), None

            # 3. Enforce per-company topic count and cumulative turn research budget.
            task_budget, exhausted_reason = budget.remaining_for_task(ticker)
            if task_budget is None:
                if corpus:
                    reused_any = reuse_corpus_evidence(
                        corpus, company=name, topic=topic, causes=causes, require_official=False
                    )
                    if reused_any is not None:
                        reused_any.warnings.append(
                            f"Research budget reached ({exhausted_reason}); reused already-fetched sources only."
                        )
                        return _cached_result(reused_any), None
                reason = exhausted_reason or "Research budget exhausted."
                empty = Evidence(
                    topic=topic, sources=[], queries=[], failed=[],
                    searches_failed=[reason], warnings=[reason], partial=True,
                    stats={"topic_cache_hit": False, "failure_reasons": ["budget_exhausted"]},
                )
                return (
                    Retrieved(value=empty, fetched_at=datetime.now(timezone.utc), from_cache=False, age_minutes=0.0),
                    reason,
                )

            # 4. Run bounded research using shared per-conversation query & page caches.
            t0 = time.perf_counter()
            ev = gather_evidence(
                data.get_research_client(),
                company=name,
                domain=domain,
                topic=topic,
                causes=causes,
                period=period,
                cache=research_cache,
                ticker=ticker,
                task_budget_seconds=task_budget,
            )
            budget.record_elapsed(time.perf_counter() - t0)
            research_cache.record_completed_topic(ticker, period_key, topic, causes, ev)
            return (
                Retrieved(
                    value=ev,
                    fetched_at=datetime.now(timezone.utc),
                    from_cache=ev.reused_from_cache,
                    age_minutes=0.0,
                ),
                None,
            )

    result, exhausted_reason = await asyncio.to_thread(run_sync)
    ev = result.value
    evidence = serialize_evidence(ev, causes)
    st.record_sources(state, st.RESEARCH_SOURCES, [s["url"] for s in evidence["sources"]])
    assessment = evidence["evidence_assessment"]
    st.record_research(state, {
        "company": name,
        "symbol": ticker,
        "topic": topic,
        "period": period or "period not determined",
        "causes": {c: v["max_supported_label"] for c, v in assessment["cause_support"].items()},
        "supporting": supporting_sources(ev, causes),
        "official_source_retrieved": assessment["official_source_retrieved"],
        "problems": inspection_problems(ev),
        "timed_out": ev.timed_out,
        "budget_exhausted": bool(exhausted_reason),
        "search_failed": bool(ev.searches_failed) and not ev.sources,
    })

    status, guidance = _research_status_and_guidance(
        ev, assessment, exhausted_reason, bool(evidence["official_sources_not_inspected"])
    )
    data.record_research_timing(
        ticker=ticker,
        topic=topic,
        period=period or "not determined",
        status="reused" if result.from_cache and status == "ok" else status,
        start_perf=started,
        stats=ev.stats,
    )

    payload = {
        "status": status,
        "company": name,
        "topic": topic,
        "period_searched": period or "not determined",
        **evidence,
        "data_retrieval": result.metadata(),
        "guidance": guidance,
    }
    if exhausted_reason:
        payload["budget_limit_reached"] = True
        payload["budget_reason"] = exhausted_reason
    return payload
