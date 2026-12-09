"""Peer candidates and like-for-like fundamental comparison inputs."""

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Literal, Mapping, Sequence

from ..data.fundamentals import (
    CompanyFundamentals,
    FundamentalMetricName,
    FundamentalPeriod,
    FundamentalUnit,
)

CandidateSymbolsBySubject = Mapping[str, Sequence[str]]
RelativePosition = Literal["subject_higher", "peer_higher", "equal"]


@dataclass(frozen=True)
class PeerComparisonCandidate:
    subject_provider_symbol: str
    peer_provider_symbol: str
    subject_company_name: str | None
    peer_company_name: str | None
    metric: FundamentalMetricName
    subject_value: Decimal
    peer_value: Decimal
    unit: FundamentalUnit
    currency: str | None
    period: FundamentalPeriod
    subject_period_end: date | None
    peer_period_end: date | None
    subject_source: str
    peer_source: str
    subject_source_field: str
    peer_source_field: str
    relative_position: RelativePosition


def build_peer_comparison_candidates(
    *,
    holdings: Mapping[str, CompanyFundamentals],
    candidate_symbols_by_subject: CandidateSymbolsBySubject,
    peer_fundamentals: Mapping[str, CompanyFundamentals],
) -> tuple[PeerComparisonCandidate, ...]:
    """Build comparisons only when units, currencies, and periods match."""
    candidates: list[PeerComparisonCandidate] = []
    seen: set[tuple[str, str, FundamentalMetricName]] = set()
    for subject_symbol, candidate_symbols in candidate_symbols_by_subject.items():
        subject = holdings.get(subject_symbol)
        if subject is None:
            continue
        for peer_symbol in candidate_symbols:
            peer = peer_fundamentals.get(peer_symbol)
            if peer is None or peer.provider_symbol == subject.provider_symbol:
                continue
            for name, subject_metric in subject.metrics.items():
                peer_metric = peer.metrics.get(name)
                if (
                    subject_metric.value is None
                    or peer_metric is None
                    or peer_metric.value is None
                    or subject_metric.unit != peer_metric.unit
                    or subject_metric.currency != peer_metric.currency
                    or subject_metric.period != peer_metric.period
                ):
                    continue
                if (
                    subject_metric.unit in ("currency", "currency_per_share")
                    and subject_metric.currency is None
                ):
                    continue

                reference = (
                    subject.provider_symbol,
                    peer.provider_symbol,
                    name,
                )
                if reference in seen:
                    continue
                seen.add(reference)
                if subject_metric.value > peer_metric.value:
                    relative_position: RelativePosition = "subject_higher"
                elif subject_metric.value < peer_metric.value:
                    relative_position = "peer_higher"
                else:
                    relative_position = "equal"

                candidates.append(
                    PeerComparisonCandidate(
                        subject_provider_symbol=subject.provider_symbol,
                        peer_provider_symbol=peer.provider_symbol,
                        subject_company_name=subject.company_name,
                        peer_company_name=peer.company_name,
                        metric=name,
                        subject_value=subject_metric.value,
                        peer_value=peer_metric.value,
                        unit=subject_metric.unit,
                        currency=subject_metric.currency,
                        period=subject_metric.period,
                        subject_period_end=subject_metric.period_end,
                        peer_period_end=peer_metric.period_end,
                        subject_source=subject.source,
                        peer_source=peer.source,
                        subject_source_field=subject_metric.source_field,
                        peer_source_field=peer_metric.source_field,
                        relative_position=relative_position,
                    )
                )
    return tuple(candidates)


def serialize_peer_comparison_candidates(
    candidates: Sequence[PeerComparisonCandidate],
) -> list[dict[str, object]]:
    """Serialize comparable values for grounded analyst interpretation."""
    return [
        {
            "subject_provider_symbol": item.subject_provider_symbol,
            "peer_provider_symbol": item.peer_provider_symbol,
            "subject_company_name": item.subject_company_name,
            "peer_company_name": item.peer_company_name,
            "metric": item.metric,
            "subject_value": str(item.subject_value),
            "peer_value": str(item.peer_value),
            "unit": item.unit,
            "currency": item.currency,
            "period": item.period,
            "subject_period_end": (
                item.subject_period_end.isoformat()
                if item.subject_period_end is not None
                else None
            ),
            "peer_period_end": (
                item.peer_period_end.isoformat()
                if item.peer_period_end is not None
                else None
            ),
            "subject_source": item.subject_source,
            "peer_source": item.peer_source,
            "subject_source_field": item.subject_source_field,
            "peer_source_field": item.peer_source_field,
            "relative_position": item.relative_position,
        }
        for item in candidates
    ]
