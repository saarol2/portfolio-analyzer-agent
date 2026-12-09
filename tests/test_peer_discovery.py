import unittest
from datetime import datetime, timezone
from types import MappingProxyType

from portfolio_analyzer.cli import _fetch_discovered_peer_fundamentals
from portfolio_analyzer.fundamentals import (
    CompanyFundamentals,
    FundamentalsUnavailable,
)
from portfolio_analyzer.peer_discovery import (
    MAX_PEERS_PER_HOLDING,
    PeerDiscoveryDraft,
    PeerDiscoveryValidationError,
    PeerSuggestionDraft,
    create_peer_discovery_agent,
    serialize_company_profiles,
    validate_peer_suggestions,
)


def _company(symbol: str, *, business_summary: str | None = None) -> CompanyFundamentals:
    return CompanyFundamentals(
        provider_symbol=symbol,
        company_name=f"{symbol} Corporation",
        sector="Technology",
        industry="Software",
        quote_currency="USD",
        financial_currency="USD",
        metrics=MappingProxyType({}),
        source="Test provider",
        fetched_at=datetime(2026, 12, 8, tzinfo=timezone.utc),
        business_summary=business_summary,
    )


class PeerDiscoveryTests(unittest.TestCase):
    def test_serializes_profile_evidence_for_candidate_discovery(self) -> None:
        profiles = serialize_company_profiles(
            (_company("HOLD", business_summary="Provides cloud services."),)
        )

        self.assertEqual(
            profiles["companies"][0]["business_summary"],
            "Provides cloud services.",
        )
        self.assertNotIn("metrics", profiles["companies"][0])

    def test_validates_symbols_deduplicates_and_caps_candidates(self) -> None:
        candidates = [
            PeerSuggestionDraft(
                subject_provider_symbol="HOLD",
                peer_provider_symbol=f"PEER{index}",
                suggested_company_name=f"Peer {index}",
                rationale="Shares a core business line.",
            )
            for index in range(MAX_PEERS_PER_HOLDING + 1)
        ]
        candidates.extend(
            (
                PeerSuggestionDraft(
                    subject_provider_symbol="HOLD",
                    peer_provider_symbol="PEER0",
                    suggested_company_name="Peer 0",
                    rationale="Duplicate candidate.",
                ),
                PeerSuggestionDraft(
                    subject_provider_symbol="HOLD",
                    peer_provider_symbol="NOT A TICKER",
                    suggested_company_name="Invalid",
                    rationale="Invalid symbol.",
                ),
            )
        )

        suggestions, warnings = validate_peer_suggestions(
            PeerDiscoveryDraft(suggestions=candidates),
            (_company("HOLD"),),
        )

        self.assertEqual(
            [suggestion.peer_provider_symbol for suggestion in suggestions],
            ["PEER0", "PEER1"],
        )
        self.assertTrue(any("limit is" in warning for warning in warnings))
        self.assertTrue(any("invalid Yahoo peer symbol" in warning for warning in warnings))
        self.assertTrue(any("duplicate peer suggestion" in warning for warning in warnings))

    def test_rejects_candidate_for_unknown_portfolio_holding(self) -> None:
        draft = PeerDiscoveryDraft(
            suggestions=[
                PeerSuggestionDraft(
                    subject_provider_symbol="UNKNOWN",
                    peer_provider_symbol="PEER",
                    suggested_company_name="Peer Corporation",
                    rationale="Shares products.",
                )
            ]
        )

        with self.assertRaises(PeerDiscoveryValidationError):
            validate_peer_suggestions(draft, (_company("HOLD"),))

    def test_agent_is_instructed_to_discover_bounded_peers_from_profiles(self) -> None:
        from unittest.mock import patch

        with patch(
            "portfolio_analyzer.peer_discovery.create_lehmus_model",
            return_value="openai/test-model",
        ):
            agent = create_peer_discovery_agent((_company("HOLD"),))

        self.assertEqual(agent.name, "peer_discovery")
        self.assertEqual(len(agent.tools), 1)
        self.assertIn("exactly once", agent.instruction)
        self.assertIn("up to 2", agent.instruction)
        self.assertIn("specific business overlap", agent.instruction)

    def test_fetches_unique_external_candidates_and_reuses_holding_profiles(self) -> None:
        class FakeProvider:
            def __init__(self) -> None:
                self.calls: list[str] = []

            def get_company_fundamentals(
                self,
                provider_symbol: str,
            ) -> CompanyFundamentals:
                self.calls.append(provider_symbol)
                if provider_symbol == "MISSING":
                    raise FundamentalsUnavailable("No profile returned.")
                return _company(provider_symbol)

        provider = FakeProvider()
        suggestions = (
            PeerSuggestionDraft(
                subject_provider_symbol="HOLD",
                peer_provider_symbol="HELD2",
                suggested_company_name="Held company",
                rationale="Shares a business line.",
            ),
            PeerSuggestionDraft(
                subject_provider_symbol="HOLD",
                peer_provider_symbol="PEER",
                suggested_company_name="Peer Corporation",
                rationale="Shares a business line.",
            ),
            PeerSuggestionDraft(
                subject_provider_symbol="HOLD",
                peer_provider_symbol="MISSING",
                suggested_company_name="Missing Corporation",
                rationale="Possible overlap.",
            ),
            PeerSuggestionDraft(
                subject_provider_symbol="HOLD2",
                peer_provider_symbol="PEER",
                suggested_company_name="Peer Corporation",
                rationale="Shares a business line.",
            ),
        )

        retrieved, warnings = _fetch_discovered_peer_fundamentals(
            suggestions,
            (_company("HOLD"), _company("HELD2")),
            provider,
        )

        self.assertEqual(provider.calls, ["PEER", "MISSING"])
        self.assertEqual([company.provider_symbol for company in retrieved], ["PEER"])
        self.assertTrue(any("MISSING" in warning for warning in warnings))


if __name__ == "__main__":
    unittest.main()
