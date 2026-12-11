"""Lightweight, toggleable performance instrumentation using time.perf_counter()."""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass
from typing import Any


def timing_enabled_from_env() -> bool:
    """Return True when PORTFOLIO_ANALYZER_TIMING is set to a truthy value."""
    return os.getenv("PORTFOLIO_ANALYZER_TIMING", "").strip().lower() in {
        "1", "true", "yes", "on",
    }


@dataclass(frozen=True)
class ModelCallTiming:
    agent: str
    start_s: float
    end_s: float
    duration_s: float
    output_chars: int = 0
    thought_chars: int = 0
    tool_calls: tuple[str, ...] = ()
    error: str | None = None


@dataclass(frozen=True)
class ToolCallTiming:
    agent: str
    tool: str
    start_s: float
    end_s: float
    duration_s: float
    error: str | None = None


@dataclass(frozen=True)
class DataRequestTiming:
    kind: str
    identifier: str
    from_cache: bool
    attempts: int
    retries: int
    start_s: float
    end_s: float
    duration_s: float
    error: str | None = None


@dataclass(frozen=True)
class ResearchTiming:
    ticker: str
    topic: str
    period: str
    status: str
    start_s: float
    end_s: float
    total_s: float
    search_s: float = 0.0
    search_queries: int = 0
    search_cache_hits: int = 0
    search_results: int = 0
    search_retries: int = 0
    search_failures: int = 0
    url_validation_s: float = 0.0
    urls_rejected: int = 0
    html_fetch_s: float = 0.0
    pdf_fetch_s: float = 0.0
    passage_selection_s: float = 0.0
    docs_fetched: int = 0
    docs_reused: int = 0
    docs_rejected: int = 0
    docs_inspected: int = 0
    topic_cache_hit: bool = False
    fetch_retries: int = 0
    failure_reasons: tuple[str, ...] = ()


def _wall_span(intervals: list[tuple[float, float]]) -> float:
    """Union wall-clock duration of possibly overlapping (start, end) intervals."""
    if not intervals:
        return 0.0
    ordered = sorted(intervals)
    total = 0.0
    cur_start, cur_end = ordered[0]
    for start, end in ordered[1:]:
        if start <= cur_end:
            cur_end = max(cur_end, end)
        else:
            total += max(0.0, cur_end - cur_start)
            cur_start, cur_end = start, end
    total += max(0.0, cur_end - cur_start)
    return total


@dataclass(frozen=True)
class TurnTiming:
    total_s: float
    model_calls: tuple[ModelCallTiming, ...] = ()
    tool_calls: tuple[ToolCallTiming, ...] = ()
    data_requests: tuple[DataRequestTiming, ...] = ()
    research_calls: tuple[ResearchTiming, ...] = ()

    def phases(self) -> dict[str, float]:
        """Wall-clock duration of major execution phases."""
        manager_models = [m for m in self.model_calls if m.agent == "portfolio_manager"]
        specialist_models = [m for m in self.model_calls if m.agent != "portfolio_manager"]
        specialist_tools = [t for t in self.tool_calls if t.agent != "portfolio_manager"]
        full_call = next(
            (t for t in self.tool_calls if t.agent == "portfolio_manager" and t.tool == "full_portfolio_analysis"),
            None,
        )
        result: dict[str, float] = {"total_s": round(self.total_s, 3)}
        if manager_models:
            result["manager_routing_s"] = round(manager_models[0].duration_s, 3)
            if len(manager_models) > 1:
                result["manager_synthesis_s"] = round(
                    sum(m.duration_s for m in manager_models[1:]), 3
                )
        if full_call is not None:
            result["full_portfolio_analysis_s"] = round(full_call.duration_s, 3)
        if specialist_models:
            result["specialist_models_wall_s"] = round(
                _wall_span([(m.start_s, m.end_s) for m in specialist_models]), 3
            )
            result["specialist_models_sum_s"] = round(
                sum(m.duration_s for m in specialist_models), 3
            )
        if specialist_tools:
            result["specialist_tools_wall_s"] = round(
                _wall_span([(t.start_s, t.end_s) for t in specialist_tools]), 3
            )
            result["specialist_tools_sum_s"] = round(
                sum(t.duration_s for t in specialist_tools), 3
            )
        if self.research_calls:
            result["research_wall_s"] = round(
                _wall_span([(r.start_s, r.end_s) for r in self.research_calls]), 3
            )
            result["research_sum_s"] = round(
                sum(r.total_s for r in self.research_calls), 3
            )
        return result

    def yahoo_summary(self) -> dict[str, Any]:
        """Counts, cache hits, retries, and durations for data requests."""
        total = len(self.data_requests)
        cache_hits = sum(1 for r in self.data_requests if r.from_cache)
        fresh = total - cache_hits
        retries = sum(r.retries for r in self.data_requests)
        by_kind: dict[str, dict[str, Any]] = {}
        for req in self.data_requests:
            entry = by_kind.setdefault(
                req.kind,
                {"count": 0, "fresh": 0, "cache_hits": 0, "retries": 0, "sum_s": 0.0, "max_s": 0.0},
            )
            entry["count"] += 1
            if req.from_cache:
                entry["cache_hits"] += 1
            else:
                entry["fresh"] += 1
            entry["retries"] += req.retries
            entry["sum_s"] = round(entry["sum_s"] + req.duration_s, 3)
            entry["max_s"] = round(max(entry["max_s"], req.duration_s), 3)
        fresh_intervals = [(r.start_s, r.end_s) for r in self.data_requests if not r.from_cache]
        return {
            "total_requests": total,
            "fresh_requests": fresh,
            "cache_hits": cache_hits,
            "retries": retries,
            "fresh_wall_s": round(_wall_span(fresh_intervals), 3),
            "fresh_sum_s": round(sum(r.duration_s for r in self.data_requests if not r.from_cache), 3),
            "by_kind": by_kind,
        }

    def research_summary(self) -> dict[str, Any]:
        """Aggregate research timing metrics across all research calls in this turn."""
        calls = self.research_calls
        intervals = [(r.start_s, r.end_s) for r in calls]
        return {
            "calls": len(calls),
            "topic_cache_hits": sum(1 for r in calls if r.topic_cache_hit),
            "wall_s": round(_wall_span(intervals), 3),
            "sum_s": round(sum(r.total_s for r in calls), 3),
            "search_s": round(sum(r.search_s for r in calls), 3),
            "search_queries": sum(r.search_queries for r in calls),
            "search_cache_hits": sum(r.search_cache_hits for r in calls),
            "search_results": sum(r.search_results for r in calls),
            "search_retries": sum(r.search_retries for r in calls),
            "url_validation_s": round(sum(r.url_validation_s for r in calls), 3),
            "urls_rejected": sum(r.urls_rejected for r in calls),
            "html_fetch_s": round(sum(r.html_fetch_s for r in calls), 3),
            "pdf_fetch_s": round(sum(r.pdf_fetch_s for r in calls), 3),
            "passage_selection_s": round(sum(r.passage_selection_s for r in calls), 3),
            "docs_fetched": sum(r.docs_fetched for r in calls),
            "docs_reused": sum(r.docs_reused for r in calls),
            "docs_rejected": sum(r.docs_rejected for r in calls),
            "docs_inspected": sum(r.docs_inspected for r in calls),
            "fetch_retries": sum(r.fetch_retries for r in calls),
        }

    def format_report(self) -> str:
        """Compact multi-line summary for terminal output."""
        phases = self.phases()
        yahoo = self.yahoo_summary()
        lines = [f"  [timing] total={phases['total_s']:.2f}s"]
        phase_parts = [
            f"{k.removesuffix('_s')}={v:.2f}s"
            for k, v in phases.items()
            if k != "total_s"
        ]
        if phase_parts:
            lines.append("    phases: " + ", ".join(phase_parts))
        if self.model_calls:
            lines.append("    model calls:")
            for m in self.model_calls:
                extra = f" tools={list(m.tool_calls)}" if m.tool_calls else f" out={m.output_chars}c"
                if m.thought_chars:
                    extra += f" thought={m.thought_chars}c"
                if m.error:
                    extra += f" err={m.error}"
                lines.append(
                    f"      {m.agent}: {m.duration_s:.2f}s (+{m.start_s:.2f}s..+{m.end_s:.2f}s){extra}"
                )
        if self.tool_calls:
            lines.append("    tool calls:")
            for t in self.tool_calls:
                err = f" err={t.error}" if t.error else ""
                lines.append(
                    f"      {t.agent} -> {t.tool}: {t.duration_s:.2f}s (+{t.start_s:.2f}s..+{t.end_s:.2f}s){err}"
                )
        if self.data_requests:
            lines.append(
                f"    data requests: total={yahoo['total_requests']} "
                f"fresh={yahoo['fresh_requests']} cache_hits={yahoo['cache_hits']} "
                f"retries={yahoo['retries']} wall={yahoo['fresh_wall_s']:.2f}s sum={yahoo['fresh_sum_s']:.2f}s"
            )
            for kind, stats in sorted(yahoo["by_kind"].items()):
                lines.append(
                    f"      {kind}: n={stats['count']} fresh={stats['fresh']} "
                    f"cache={stats['cache_hits']} retries={stats['retries']} "
                    f"sum={stats['sum_s']:.2f}s max={stats['max_s']:.2f}s"
                )
            slowest = sorted(
                (r for r in self.data_requests if not r.from_cache),
                key=lambda r: -r.duration_s,
            )[:5]
            if slowest:
                top = ", ".join(
                    f"{r.kind}:{r.identifier}={r.duration_s:.2f}s"
                    + (f"({r.retries}r)" if r.retries else "")
                    for r in slowest
                )
                lines.append(f"      slowest: {top}")
        if self.research_calls:
            rs = self.research_summary()
            lines.append(
                f"    research: calls={rs['calls']} cache_hits={rs['topic_cache_hits']} "
                f"wall={rs['wall_s']:.2f}s sum={rs['sum_s']:.2f}s "
                f"(search={rs['search_s']:.2f}s/{rs['search_queries']}q/{rs['search_cache_hits']}hit/{rs['search_results']}res, "
                f"val={rs['url_validation_s']:.3f}s/{rs['urls_rejected']}rej, "
                f"html={rs['html_fetch_s']:.2f}s, pdf={rs['pdf_fetch_s']:.2f}s, "
                f"passages={rs['passage_selection_s']:.3f}s, "
                f"docs={rs['docs_fetched']}fetched/{rs['docs_reused']}reused/{rs['docs_inspected']}insp/{rs['docs_rejected']}rej, "
                f"retries={rs['search_retries']}+{rs['fetch_retries']})"
            )
            for r in self.research_calls:
                fails = f" fails={list(r.failure_reasons[:3])}" if r.failure_reasons else ""
                lines.append(
                    f"      {r.ticker} [{r.period}] '{r.topic[:45]}': {r.total_s:.2f}s "
                    f"status={r.status} cache={r.topic_cache_hit} "
                    f"search={r.search_s:.2f}s({r.search_queries}q/{r.search_cache_hits}h/{r.search_results}res) "
                    f"html={r.html_fetch_s:.2f}s pdf={r.pdf_fetch_s:.2f}s pass={r.passage_selection_s:.3f}s "
                    f"docs={r.docs_fetched}f/{r.docs_reused}r/{r.docs_inspected}i/{r.docs_rejected}x{fails}"
                )
        return "\n".join(lines)


class TimingCollector:
    """Thread-safe per-turn timer for ADK callbacks and MarketDataService."""

    def __init__(self, *, enabled: bool = False) -> None:
        self.enabled = enabled
        self._lock = threading.Lock()
        self._turn_start: float | None = None
        self._pending_models: dict[str, list[float]] = {}
        self._pending_tools: dict[str, list[float]] = {}
        self._model_calls: list[ModelCallTiming] = []
        self._tool_calls: list[ToolCallTiming] = []
        self._data_requests: list[DataRequestTiming] = []
        self._research_calls: list[ResearchTiming] = []

    def begin_turn(self) -> None:
        if not self.enabled:
            return
        with self._lock:
            self._turn_start = time.perf_counter()
            self._pending_models.clear()
            self._pending_tools.clear()
            self._model_calls.clear()
            self._tool_calls.clear()
            self._data_requests.clear()
            self._research_calls.clear()

    def end_turn(self) -> TurnTiming | None:
        if not self.enabled:
            return None
        now = time.perf_counter()
        with self._lock:
            start = self._turn_start if self._turn_start is not None else now
            result = TurnTiming(
                total_s=max(0.0, now - start),
                model_calls=tuple(self._model_calls),
                tool_calls=tuple(self._tool_calls),
                data_requests=tuple(self._data_requests),
                research_calls=tuple(self._research_calls),
            )
            self._turn_start = None
            return result

    def _offset(self, ts: float) -> float:
        return max(0.0, ts - self._turn_start) if self._turn_start is not None else 0.0

    def start_model(self, key: str) -> None:
        if not self.enabled:
            return
        now = time.perf_counter()
        with self._lock:
            self._pending_models.setdefault(key, []).append(now)

    def finish_model(
        self,
        key: str,
        agent: str,
        *,
        output_chars: int = 0,
        thought_chars: int = 0,
        tool_calls: tuple[str, ...] = (),
        error: str | None = None,
    ) -> None:
        if not self.enabled:
            return
        now = time.perf_counter()
        with self._lock:
            stack = self._pending_models.get(key)
            start = stack.pop() if stack else now
            self._model_calls.append(
                ModelCallTiming(
                    agent=agent,
                    start_s=self._offset(start),
                    end_s=self._offset(now),
                    duration_s=max(0.0, now - start),
                    output_chars=output_chars,
                    thought_chars=thought_chars,
                    tool_calls=tool_calls,
                    error=error,
                )
            )

    def start_tool(self, key: str) -> None:
        if not self.enabled:
            return
        now = time.perf_counter()
        with self._lock:
            self._pending_tools.setdefault(key, []).append(now)

    def finish_tool(
        self, key: str, agent: str, tool: str, *, error: str | None = None
    ) -> None:
        if not self.enabled:
            return
        now = time.perf_counter()
        with self._lock:
            stack = self._pending_tools.get(key)
            start = stack.pop() if stack else now
            self._tool_calls.append(
                ToolCallTiming(
                    agent=agent,
                    tool=tool,
                    start_s=self._offset(start),
                    end_s=self._offset(now),
                    duration_s=max(0.0, now - start),
                    error=error,
                )
            )

    def record_data_request(
        self,
        *,
        kind: str,
        identifier: str,
        from_cache: bool,
        attempts: int,
        start_perf: float,
        end_perf: float | None = None,
        error: str | None = None,
    ) -> None:
        if not self.enabled:
            return
        end = end_perf if end_perf is not None else time.perf_counter()
        with self._lock:
            self._data_requests.append(
                DataRequestTiming(
                    kind=kind,
                    identifier=identifier,
                    from_cache=from_cache,
                    attempts=attempts,
                    retries=max(0, attempts - 1),
                    start_s=self._offset(start_perf),
                    end_s=self._offset(end),
                    duration_s=max(0.0, end - start_perf),
                    error=error,
                )
            )

    def record_research_call(
        self,
        *,
        ticker: str,
        topic: str,
        period: str,
        status: str,
        start_perf: float,
        end_perf: float | None = None,
        stats: dict[str, Any] | None = None,
    ) -> None:
        if not self.enabled:
            return
        end = end_perf if end_perf is not None else time.perf_counter()
        s = stats or {}
        with self._lock:
            self._research_calls.append(
                ResearchTiming(
                    ticker=ticker,
                    topic=topic,
                    period=period,
                    status=status,
                    start_s=self._offset(start_perf),
                    end_s=self._offset(end),
                    total_s=max(0.0, end - start_perf),
                    search_s=float(s.get("search_s", 0.0)),
                    search_queries=int(s.get("search_queries", 0)),
                    search_cache_hits=int(s.get("search_cache_hits", 0)),
                    search_results=int(s.get("search_results", 0)),
                    search_retries=int(s.get("search_retries", 0)),
                    search_failures=int(s.get("search_failures", 0)),
                    url_validation_s=float(s.get("url_validation_s", 0.0)),
                    urls_rejected=int(s.get("urls_rejected", 0)),
                    html_fetch_s=float(s.get("html_fetch_s", 0.0)),
                    pdf_fetch_s=float(s.get("pdf_fetch_s", 0.0)),
                    passage_selection_s=float(s.get("passage_selection_s", 0.0)),
                    docs_fetched=int(s.get("docs_fetched", 0)),
                    docs_reused=int(s.get("docs_reused", 0)),
                    docs_rejected=int(s.get("docs_rejected", 0)),
                    docs_inspected=int(s.get("docs_inspected", 0)),
                    topic_cache_hit=bool(s.get("topic_cache_hit", False)),
                    fetch_retries=int(s.get("fetch_retries", 0)),
                    failure_reasons=tuple(s.get("failure_reasons", ())),
                )
            )
