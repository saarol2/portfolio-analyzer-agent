import json
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

from portfolio_analyzer.cli import (
    SymbolMapError,
    YahooSymbolResolutionError,
    load_symbol_map,
    resolve_yahoo_symbols,
)
from portfolio_analyzer.portfolio import Portfolio, PortfolioHolding


def _portfolio(*holdings: tuple[str, str]) -> Portfolio:
    return Portfolio(
        holdings=tuple(
            PortfolioHolding(
                symbol=symbol,
                exchange=exchange,
                quantity=Decimal("1"),
                average_cost_per_share=Decimal("1"),
                currency="EUR",
            )
            for symbol, exchange in holdings
        )
    )


class SymbolMapTests(unittest.TestCase):
    def test_loads_and_normalizes_symbol_map_keys(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "symbols.json"
            path.write_text(
                json.dumps({" aaa | nyse ": " AAA.Y "}),
                encoding="utf-8",
            )

            self.assertEqual(
                load_symbol_map(path),
                {("AAA", "NYSE"): "AAA.Y"},
            )

    def test_rejects_malformed_symbol_map_entries(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "symbols.json"
            path.write_text(json.dumps({"AAA": "AAA.Y"}), encoding="utf-8")

            with self.assertRaisesRegex(SymbolMapError, "SYMBOL\\|EXCHANGE"):
                load_symbol_map(path)

    def test_derives_yahoo_symbols_for_supported_exchanges(self) -> None:
        portfolio = _portfolio(
            ("AAA", "NASDAQ"),
            ("BBB", "NYSE"),
            ("ATCO-B", "SFB"),
            ("NOVO-B", "CPH"),
            ("NOKIA", "HEL"),
            ("NOKIA", "HELSINKI"),
            ("NOKIA.HE", "XHEL"),
        )

        self.assertEqual(
            resolve_yahoo_symbols(portfolio),
            {
                ("AAA", "NASDAQ"): "AAA",
                ("BBB", "NYSE"): "BBB",
                ("ATCO-B", "SFB"): "ATCO-B.ST",
                ("NOVO-B", "CPH"): "NOVO-B.CO",
                ("NOKIA", "HEL"): "NOKIA.HE",
                ("NOKIA", "HELSINKI"): "NOKIA.HE",
                ("NOKIA.HE", "XHEL"): "NOKIA.HE",
            },
        )

    def test_derives_symbols_for_international_mics_from_yfinance_mapping(
        self,
    ) -> None:
        mic_suffixes = {
            "XNAS": "",
            "XNYS": "",
            "XSTO": "ST",
            "XHEL": "HE",
            "XCSE": "CO",
            "XOSL": "OL",
            "XETR": "DE",
            "XLON": "L",
            "XSWX": "SW",
            "XTSE": "TO",
            "XASX": "AX",
            "XHKG": "HK",
            "XTKS": "T",
            "XNSE": "NS",
            "XAMS": "AS",
        }
        portfolio = _portfolio(
            ("AAA", "XNAS"),
            ("BBB", "XNYS"),
            ("ATCO-A", "XSTO"),
            ("NOKIA", "XHEL"),
            ("NOVO-B", "XCSE"),
            ("EQUINOR", "XOSL"),
            ("SAP", "XETR"),
            ("SHEL", "XLON"),
            ("NESN", "XSWX"),
            ("SHOP", "XTSE"),
            ("BHP", "XASX"),
            ("0700", "XHKG"),
            ("7203", "XTKS"),
            ("RELIANCE", "XNSE"),
            ("ASML", "XAMS"),
        )

        with patch(
            "portfolio_analyzer.cli._yahoo_mic_suffixes",
            return_value=mic_suffixes,
        ):
            result = resolve_yahoo_symbols(portfolio)

        self.assertEqual(result[("AAA", "XNAS")], "AAA")
        self.assertEqual(result[("BBB", "XNYS")], "BBB")
        self.assertEqual(result[("ATCO-A", "XSTO")], "ATCO-A.ST")
        self.assertEqual(result[("NOKIA", "XHEL")], "NOKIA.HE")
        self.assertEqual(result[("NOVO-B", "XCSE")], "NOVO-B.CO")
        self.assertEqual(result[("EQUINOR", "XOSL")], "EQUINOR.OL")
        self.assertEqual(result[("SAP", "XETR")], "SAP.DE")
        self.assertEqual(result[("SHEL", "XLON")], "SHEL.L")
        self.assertEqual(result[("NESN", "XSWX")], "NESN.SW")
        self.assertEqual(result[("SHOP", "XTSE")], "SHOP.TO")
        self.assertEqual(result[("BHP", "XASX")], "BHP.AX")
        self.assertEqual(result[("0700", "XHKG")], "0700.HK")
        self.assertEqual(result[("7203", "XTKS")], "7203.T")
        self.assertEqual(result[("RELIANCE", "XNSE")], "RELIANCE.NS")
        self.assertEqual(result[("ASML", "XAMS")], "ASML.AS")

    def test_does_not_append_an_existing_yahoo_suffix(self) -> None:
        portfolio = _portfolio(
            ("ATCO-A.ST", "XSTO"),
            ("SHEL.L", "XLON"),
            ("NOKIA.HE", "HEL"),
        )
        mic_suffixes = {
            "XSTO": "ST",
            "XLON": "L",
            "XHEL": "HE",
        }

        with patch(
            "portfolio_analyzer.cli._yahoo_mic_suffixes",
            return_value=mic_suffixes,
        ):
            result = resolve_yahoo_symbols(portfolio)

        self.assertEqual(result[("ATCO-A.ST", "XSTO")], "ATCO-A.ST")
        self.assertEqual(result[("SHEL.L", "XLON")], "SHEL.L")
        self.assertEqual(result[("NOKIA.HE", "HEL")], "NOKIA.HE")

    def test_keeps_legacy_exchange_support_if_yfinance_mapping_is_unavailable(
        self,
    ) -> None:
        with patch(
            "yfinance.const._MIC_TO_YAHOO_SUFFIX",
            None,
            create=True,
        ):
            result = resolve_yahoo_symbols(
                _portfolio(("ATCO-B", "SFB"), ("NOKIA", "HELSINKI"))
            )

        self.assertEqual(result[("ATCO-B", "SFB")], "ATCO-B.ST")
        self.assertEqual(result[("NOKIA", "HELSINKI")], "NOKIA.HE")

    def test_uses_explicit_override_for_exceptional_ticker(self) -> None:
        portfolio = _portfolio(("BRK-B", "NYSE"))

        self.assertEqual(
            resolve_yahoo_symbols(
                portfolio,
                overrides={("BRK-B", "NYSE"): "BRK.B"},
            ),
            {("BRK-B", "NYSE"): "BRK.B"},
        )

    def test_rejects_unknown_exchange_without_override(self) -> None:
        with self.assertRaisesRegex(
            YahooSymbolResolutionError,
            "Unsupported exchange 'LSE'.*--symbol-map",
        ):
            resolve_yahoo_symbols(_portfolio(("AAA", "LSE")))

    def test_rejects_overrides_for_other_holdings(self) -> None:
        with self.assertRaisesRegex(
            YahooSymbolResolutionError,
            "overrides do not match portfolio holdings",
        ):
            resolve_yahoo_symbols(
                _portfolio(("AAA", "NYSE")),
                overrides={("BBB", "NYSE"): "BBB"},
            )


if __name__ == "__main__":
    unittest.main()
