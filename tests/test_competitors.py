import unittest
from datetime import date, datetime, timezone
from decimal import Decimal
from types import MappingProxyType

from portfolio_analyzer.analytics.competitors import (
    build_peer_comparison_candidates,
    serialize_peer_comparison_candidates,
)
from portfolio_analyzer.data.fundamentals import (
    CompanyFundamentals,
    FundamentalMetric,
)


def _company(
    symbol: str,
    metrics: dict[str, FundamentalMetric],
) -> CompanyFundamentals:
    return CompanyFundamentals(
        provider_symbol=symbol,
        company_name=f"{symbol} Corp",
        sector="Technology",
        industry="Software",
        quote_currency="USD",
        financial_currency="USD",
        metrics=MappingProxyType(metrics),
        source="Test provider",
        fetched_at=datetime(2025, 1, 5, tzinfo=timezone.utc),
    )


def _metric(
    name: str,
    value: str | None,
    *,
    unit: str = "currency",
    currency: str | None = "USD",
    period: str = "trailing_12_months",
) -> FundamentalMetric:
    return FundamentalMetric(
        name=name,
        value=Decimal(value) if value is not None else None,
        unit=unit,
        currency=currency,
        period=period,
        period_end=date(2024, 12, 31),
        source_field=name,
    )


class PeerComparisonTests(unittest.TestCase):
    def test_compares_only_metrics_with_matching_units_currencies_and_periods(
        self,
    ) -> None:
        subject = _company(
            "AAA",
            {
                "revenue_ttm": _metric("revenue_ttm", "100"),
                "trailing_pe": _metric(
                    "trailing_pe",
                    "20",
                    unit="ratio",
                    currency=None,
                ),
                "dividend_yield": _metric(
                    "dividend_yield",
                    "0.02",
                    unit="fraction",
                    currency=None,
                    period="current",
                ),
                "forward_eps": _metric(
                    "forward_eps",
                    "2",
                    unit="currency_per_share",
                    period="forward",
                ),
            },
        )
        peer = _company(
            "PEER",
            {
                "revenue_ttm": _metric("revenue_ttm", "80"),
                "trailing_pe": _metric(
                    "trailing_pe",
                    "25",
                    unit="ratio",
                    currency=None,
                ),
                "dividend_yield": _metric(
                    "dividend_yield",
                    "0.04",
                    unit="fraction",
                    currency=None,
                    period="current",
                ),
                "forward_eps": _metric(
                    "forward_eps",
                    "3",
                    unit="currency_per_share",
                    currency="EUR",
                    period="forward",
                ),
            },
        )

        candidates = build_peer_comparison_candidates(
            holdings={"AAA": subject},
            candidate_symbols_by_subject={"AAA": ["PEER"]},
            peer_fundamentals={"PEER": peer},
        )

        self.assertEqual(
            {candidate.metric for candidate in candidates},
            {"revenue_ttm", "trailing_pe", "dividend_yield"},
        )
        revenue = next(
            candidate for candidate in candidates
            if candidate.metric == "revenue_ttm"
        )
        self.assertEqual(revenue.relative_position, "subject_higher")
        self.assertEqual(revenue.subject_value, Decimal("100"))
        self.assertEqual(revenue.peer_value, Decimal("80"))

    def test_serializes_comparison_metadata_and_source_fields(self) -> None:
        subject = _company(
            "AAA",
            {"trailing_pe": _metric(
                "trailing_pe",
                "20",
                unit="ratio",
                currency=None,
            )},
        )
        peer = _company(
            "PEER",
            {"trailing_pe": _metric(
                "trailing_pe",
                "20",
                unit="ratio",
                currency=None,
            )},
        )

        payload = serialize_peer_comparison_candidates(
            build_peer_comparison_candidates(
                holdings={"AAA": subject},
                candidate_symbols_by_subject={"AAA": ["PEER"]},
                peer_fundamentals={"PEER": peer},
            )
        )

        self.assertEqual(payload[0]["relative_position"], "equal")
        self.assertEqual(payload[0]["subject_value"], "20")
        self.assertEqual(payload[0]["period"], "trailing_12_months")
        self.assertEqual(payload[0]["subject_source_field"], "trailing_pe")


if __name__ == "__main__":
    unittest.main()
