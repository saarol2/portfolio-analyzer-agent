"""Deterministic rendering of the combined portfolio analysis report."""

from decimal import Decimal
from typing import Sequence

from .analysis_service import AnalysisResult
from .financial_analyst import (
    FinancialAnalysis,
    FinancialFinding,
    FinancialPeerSelection,
)
from .fundamentals import CompanyFundamentals
from .news_analyst import NewsAnalysis
from .peer_discovery import PeerSuggestionDraft
from .risk_analyst import RiskAnalysis


def render_portfolio_report(
    result: AnalysisResult,
    *,
    financial_analysis: FinancialAnalysis | None,
    news_analysis: NewsAnalysis | None,
    risk_analysis: RiskAnalysis | None,
    peer_suggestions: Sequence[PeerSuggestionDraft] = (),
    peer_fundamentals: Sequence[CompanyFundamentals] = (),
    analysis_errors: Sequence[str] = (),
    analysis_warnings: Sequence[str] = (),
) -> str:
    """Render validated analysis results as one readable Markdown report."""
    valuation = result.valuation
    risk = result.risk
    lines = [
        "# Portfolio Analysis Report",
        "",
        f"Analysis snapshot: {result.snapshot.created_at.isoformat()}",
        "",
    ]
    if analysis_errors:
        lines.extend(
            (
                "## Status",
                "",
                "This report is partial because one or more analyst agents did "
                "not complete.",
                "",
            )
        )
    lines.extend(
        (
            "## Executive Summary",
            "",
            (
                f"The estimated portfolio value is "
                f"{_money(valuation.total_market_value_base, valuation.base_currency)} "
                f"across {len(valuation.holdings)} holdings."
            ),
        )
    )
    if valuation.holdings:
        largest_holding = max(
            valuation.holdings,
            key=lambda holding: holding.allocation_percent,
        )
        lines.append(
            f"The largest position is {largest_holding.symbol}/"
            f"{largest_holding.exchange} at "
            f"{_percent(largest_holding.allocation_percent)} of the portfolio."
        )
    lines.extend(
        (
            f"Historical portfolio volatility is "
            f"{_percent(risk.annualized_volatility_percent)} and maximum "
            f"drawdown is {_percent(risk.maximum_drawdown_percent)} over "
            f"{risk.observations} return observations.",
            "",
            "## Portfolio Overview",
            "",
            "### Holdings",
            "",
            "| Holding | Currency | Estimated value (base) | Allocation |",
            "| --- | --- | ---: | ---: |",
        )
    )
    for holding in valuation.holdings:
        lines.append(
            f"| {holding.symbol}/{holding.exchange} | {holding.currency} | "
            f"{_money(holding.market_value_base, valuation.base_currency)} | "
            f"{_percent(holding.allocation_percent)} |"
        )

    lines.extend(
        (
            "",
            "### Currency Exposure",
            "",
            "| Currency | Estimated value (base) | Allocation |",
            "| --- | ---: | ---: |",
        )
    )
    for allocation in valuation.currency_allocations:
        lines.append(
            f"| {allocation.currency} | "
            f"{_money(allocation.market_value_base, valuation.base_currency)} | "
            f"{_percent(allocation.allocation_percent)} |"
        )

    sector_allocations = _sector_allocations(result)
    if sector_allocations:
        lines.extend(
            (
                "",
                "### Sector Exposure",
                "",
                "Based on provider-reported company sectors; unavailable sectors "
                "are grouped as 'Not reported'.",
                "",
                "| Sector | Allocation |",
                "| --- | ---: |",
            )
        )
        lines.extend(
            f"| {sector} | {_percent(weight)} |"
            for sector, weight in sector_allocations
        )

    lines.extend(("", "## Financial Analysis", ""))
    if financial_analysis is None:
        if any(
            error.startswith("Financial Analyst failed:")
            for error in analysis_errors
        ):
            lines.append(
                "Not produced: the Financial Analyst failed; see Data Availability."
            )
        else:
            lines.append("Not produced: no company fundamentals were available.")
    else:
        lines.extend(
            (
                _inline(financial_analysis.summary),
                "",
            )
        )
        for company in financial_analysis.companies:
            label = company.company_name or company.provider_symbol
            lines.extend(
                (
                    f"### {_inline(label)} ({company.provider_symbol})",
                    "",
                    f"Sector: {_inline(company.sector or 'Not reported')}; "
                    f"industry: {_inline(company.industry or 'Not reported')}.",
                    f"Available metrics: {company.available_metric_count}.",
                    f"Source: {_inline(company.source)}.",
                )
            )
            if company.findings:
                for finding in company.findings:
                    lines.append(f"- {_financial_finding(finding)}")
            else:
                lines.append("- No metric findings were selected.")
            lines.append("")
        lines.extend(
            (
                f"Limitations: {_inline(financial_analysis.limitations)}",
                "",
            )
        )
    lines.extend(
        (
            "### Automatically Identified Potential Competitors",
            "",
            "Discovery status is shown for every portfolio holding. Suggested "
            "relationships are not independently verified.",
            "",
        )
    )
    _append_peer_discovery_status(
        lines,
        result,
        financial_analysis=financial_analysis,
        peer_suggestions=peer_suggestions,
        peer_fundamentals=peer_fundamentals,
        analysis_errors=analysis_errors,
    )

    lines.extend(("", "### Peer Financial Comparisons", ""))
    if financial_analysis is None:
        lines.append("Not produced.")
    elif not financial_analysis.peer_comparisons:
        lines.append("No compatible peer metric comparisons were available.")
    else:
        for comparison in financial_analysis.peer_comparisons:
            subject_name = (
                comparison.subject_company_name
                or comparison.subject_provider_symbol
            )
            peer_name = (
                comparison.peer_company_name
                or comparison.peer_provider_symbol
            )
            subject_value = _metric_value(
                comparison.subject_value,
                comparison.unit,
                comparison.currency,
            )
            peer_value = _metric_value(
                comparison.peer_value,
                comparison.unit,
                comparison.currency,
            )
            period = comparison.period.replace("_", " ")
            period_ends = (
                f"; period ends {comparison.subject_period_end or 'unknown'} "
                f"and {comparison.peer_period_end or 'unknown'}"
            )
            lines.extend(
                (
                    f"- **{_inline(subject_name)} vs "
                    f"{_inline(peer_name)} - {comparison.metric}**: "
                    f"{subject_value} vs {peer_value}; "
                    f"{comparison.relative_position.replace('_', ' ')} "
                    f"for the portfolio holding ({period}{period_ends}).",
                    f"  - {_inline(comparison.interpretation)}",
                    f"  - Sources: {_inline(comparison.subject_source)} "
                    f"(`{comparison.subject_source_field}`); "
                    f"{_inline(comparison.peer_source)} "
                    f"(`{comparison.peer_source_field}`).",
                )
            )
    lines.append("")

    lines.extend(("", "## News Analysis", ""))
    if news_analysis is None:
        lines.append("Not produced: no recent company news was available.")
    else:
        lines.extend((_inline(news_analysis.summary), ""))
        for company in news_analysis.companies:
            lines.extend(
                (
                    f"### {company.provider_symbol}",
                    "",
                    f"Source: {_inline(company.source)}.",
                    f"Fresh articles available: {company.available_article_count}; "
                    f"freshness window: "
                    f"{company.freshness_window_days if company.freshness_window_days is not None else 'unspecified'} "
                    "days.",
                )
            )
            if not company.findings:
                lines.append(
                    "- No relevant developments were selected from the "
                    "available fresh articles."
                )
            for finding in company.findings:
                lines.extend(
                    (
                        f"- **{_inline(finding.title)}** "
                        f"({finding.evidence_status}; {finding.impact_category})",
                        f"  - {_inline(finding.summary)}",
                        f"  - Possible implication: "
                        f"{_inline(finding.potential_implication)}",
                        f"  - Source: {_inline(finding.publisher or 'Unknown publisher')}; "
                        f"published {_inline(_publication_date(finding.published_at))}; "
                        f"{_inline(finding.url or 'URL unavailable')}",
                    )
                )
            lines.append("")
        lines.extend(
            (f"Limitations: {_inline(news_analysis.limitations)}", "")
        )

    lines.extend(
        (
            "## Portfolio Risk",
            "",
            f"Methodology: {_inline(risk.methodology)}",
            f"Return observations: {risk.observations}.",
            f"Annualized volatility: "
            f"{_percent(risk.annualized_volatility_percent)}.",
            f"Maximum drawdown: {_percent(risk.maximum_drawdown_percent)}.",
            f"Concentration HHI: {valuation.concentration_hhi:.3f} "
            "(sum of squared holding weights; higher values indicate greater "
            "concentration).",
            "",
            "### Historical Risk by Holding",
            "",
            "| Holding | Observations | Annualized volatility | Maximum drawdown |",
            "| --- | ---: | ---: | ---: |",
        )
    )
    for holding in risk.holdings:
        lines.append(
            f"| {holding.symbol}/{holding.exchange} | {holding.observations} | "
            f"{_percent(holding.annualized_volatility_percent)} | "
            f"{_percent(holding.maximum_drawdown_percent)} |"
        )
    if risk.correlations:
        lines.extend(
            (
                "",
                "### Pairwise Historical Correlations",
                "",
                "| Pair | Observations | Correlation |",
                "| --- | ---: | ---: |",
            )
        )
        for correlation in risk.correlations:
            lines.append(
                f"| {correlation.first_symbol}/{correlation.second_symbol} | "
                f"{correlation.observations} | "
                f"{_format_risk_value('correlation', correlation.correlation)} |"
            )

    lines.extend(("", "### Risk Analyst Interpretation", ""))
    if risk_analysis is None:
        lines.append("Not produced.")
    else:
        lines.extend((_inline(risk_analysis.summary), ""))
        for finding in risk_analysis.key_observations:
            lines.append(
                f"- **{_inline(finding.metric)}** ({_inline(finding.scope)}): "
                f"{_format_risk_value(finding.metric, finding.value)} - "
                f"{_inline(finding.interpretation)}"
            )
        lines.extend(("", f"Limitations: {_inline(risk_analysis.limitations)}", ""))

    warnings = (*_data_warnings(result), *analysis_warnings)
    lines.extend(("## Data Availability", ""))
    if analysis_errors:
        lines.extend(
            (
                "### Analyst Errors",
                "",
                *(f"- {_inline(error)}" for error in analysis_errors),
                "",
            )
        )
    if warnings:
        lines.extend(f"- {_inline(warning)}" for warning in warnings)
    else:
        lines.append(
            "No provider warnings or optional-data retrieval issues were recorded."
        )

    lines.extend(
        (
            "",
            "## Important Limitations",
            "",
            "Portfolio values are estimates based on retrieved market prices and "
            "currency rates, not live brokerage balances or executable prices. "
            "Historical risk describes past data and does not predict future "
            "results. This report is informational only; it is not personalized "
            "financial advice or a recommendation to buy, sell, or hold any "
            "security.",
            "",
        )
    )
    return "\n".join(lines)


def _sector_allocations(
    result: AnalysisResult,
) -> list[tuple[str, Decimal]]:
    allocations: dict[str, Decimal] = {}
    for holding in result.valuation.holdings:
        company = result.snapshot.fundamentals.get(
            (holding.symbol, holding.exchange)
        )
        sector = company.sector if company is not None else None
        label = sector or "Not reported"
        allocations[label] = (
            allocations.get(label, Decimal("0")) + holding.allocation_percent
        )
    return sorted(allocations.items(), key=lambda item: (-item[1], item[0]))


def _financial_finding(finding: FinancialFinding) -> str:
    if finding.value is None:
        value = "unavailable"
    else:
        value = _metric_value(
            finding.value,
            finding.unit,
            finding.currency,
        )
    period = finding.period.replace("_", " ")
    if finding.period_end:
        period += f", ending {finding.period_end}"
    return (
        f"**{finding.metric}**: {value} "
        f"({period}; source field `{finding.source_field}`). "
        f"{_inline(finding.interpretation)}"
    )


def _append_peer_discovery_status(
    lines: list[str],
    result: AnalysisResult,
    *,
    financial_analysis: FinancialAnalysis | None,
    peer_suggestions: Sequence[PeerSuggestionDraft],
    peer_fundamentals: Sequence[CompanyFundamentals],
    analysis_errors: Sequence[str],
) -> None:
    suggestions_by_subject: dict[str, list[PeerSuggestionDraft]] = {}
    for suggestion in peer_suggestions:
        suggestions_by_subject.setdefault(
            suggestion.subject_provider_symbol.casefold(),
            [],
        ).append(suggestion)

    selections_by_pair: dict[
        tuple[str, str],
        FinancialPeerSelection,
    ] = {}
    if financial_analysis is not None:
        selections_by_pair = {
            (
                selection.subject_provider_symbol.casefold(),
                selection.peer_provider_symbol.casefold(),
            ): selection
            for selection in financial_analysis.peer_selections
        }

    profiles_by_symbol = {
        company.provider_symbol.casefold(): company
        for company in (
            *result.snapshot.fundamentals.values(),
            *peer_fundamentals,
        )
    }
    discovery_failed = any(
        error.startswith("Peer Discovery failed:")
        for error in analysis_errors
    )

    for holding in result.valuation.holdings:
        key = (holding.symbol, holding.exchange)
        company = result.snapshot.fundamentals.get(key)
        provider_symbol = (
            company.provider_symbol
            if company is not None
            else result.snapshot.provider_symbols.get(key, holding.symbol)
        )
        company_name = (
            getattr(company, "company_name", None) if company is not None else None
        ) or holding.symbol
        subject_key = provider_symbol.casefold()
        lines.append(f"#### {_inline(company_name)} ({provider_symbol})")

        if company is None:
            lines.append(
                "- Not evaluated: company profile and fundamentals were unavailable."
            )
            lines.append("")
            continue

        suggestions = suggestions_by_subject.get(subject_key, [])
        if not suggestions:
            if discovery_failed:
                lines.append(
                    "- Not evaluated: Peer Discovery failed before candidates "
                    "could be identified."
                )
            else:
                lines.append("- Peer Discovery returned no candidates for this holding.")
            lines.append("")
            continue

        for suggestion in suggestions:
            peer_key = suggestion.peer_provider_symbol.casefold()
            selection = selections_by_pair.get((subject_key, peer_key))
            peer_profile = profiles_by_symbol.get(peer_key)
            peer_name = (
                getattr(peer_profile, "company_name", None)
                if peer_profile is not None
                else None
            ) or suggestion.suggested_company_name

            if selection is not None:
                status = "Selected by Financial Analyst."
            elif peer_profile is None:
                status = (
                    "Not assessed: Yahoo Finance did not provide a usable "
                    "company profile."
                )
            elif financial_analysis is None:
                status = (
                    "Pending review: the Financial Analyst did not complete."
                )
            else:
                status = (
                    "Not selected by Financial Analyst; no rejection explanation "
                    "was returned."
                )

            lines.append(
                f"- **{_inline(peer_name)} ({suggestion.peer_provider_symbol})** - "
                f"{status}"
            )
            lines.append(
                f"  - Why suggested: {_inline(suggestion.rationale)}"
            )
            if selection is not None:
                lines.append(
                    f"  - Profile assessment: {_inline(selection.rationale)}"
                )
        lines.append("")


def _metric_value(
    value: str,
    unit: str,
    currency: str | None,
) -> str:
    number = Decimal(value)
    if unit == "fraction":
        return f"{number * Decimal('100'):,.2f}%"
    if unit == "ratio":
        return f"{number:,.2f}x"
    if unit == "currency_per_share":
        per_share = _money(number, currency) if currency else f"{number:,.2f}"
        return f"{per_share}/share"
    return _money(number, currency) if currency else f"{number:,.2f}"


def _format_risk_value(metric: str, value: float | None) -> str:
    if value is None:
        return "Value unavailable"
    if metric == "correlation":
        return f"{value:.2f}"
    return f"{value:.2f}%"


def _money(value: Decimal, currency: str) -> str:
    return f"{value:,.2f} {currency}"


def _percent(value: Decimal | float | None) -> str:
    return "Not available" if value is None else f"{value:.2f}%"


def _publication_date(value: str | None) -> str:
    return value[:10] if value else "date unavailable"


def _inline(value: str) -> str:
    return " ".join(value.split())


def _data_warnings(result: AnalysisResult) -> list[str]:
    warnings = list(result.snapshot.warnings)
    warnings.extend(
        f"{issue.data_kind} {issue.identifier}: {issue.message}"
        for issue in result.snapshot.issues
    )
    warnings.extend(result.risk.warnings)
    return list(dict.fromkeys(warnings))
