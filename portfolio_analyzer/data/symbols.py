"""Mapping of portfolio CSV holdings to Yahoo Finance ticker symbols."""

import json
from collections.abc import Mapping
from pathlib import Path

from .portfolio import Portfolio
from .snapshot import HoldingKey


class SymbolMapError(ValueError):
    """Raised when a Yahoo symbol override file is malformed."""


class YahooSymbolResolutionError(ValueError):
    """Raised when a holding cannot be mapped to a Yahoo Finance symbol."""


_EXCHANGE_ALIASES_TO_MIC = {
    "NASDAQ": "XNAS",
    "NYSE": "XNYS",
    "SFB": "XSTO",
    "STO": "XSTO",
    "STOCKHOLM": "XSTO",
    "CPH": "XCSE",
    "CSE": "XCSE",
    "COPENHAGEN": "XCSE",
    "HEL": "XHEL",
    "XHEL": "XHEL",
    "HELSINKI": "XHEL",
    "OSL": "XOSL",
    "OSE": "XOSL",
    "XETRA": "XETR",
    "ETR": "XETR",
    "GER": "XETR",
    "FRA": "XFRA",
    "AMS": "XAMS",
    "AEB": "XAMS",
    "SWX": "XSWX",
    "SIX": "XSWX",
    "EBS": "XSWX",
    "LSE": "XLON",
    "LON": "XLON",
    "PAR": "XPAR",
    "EPA": "XPAR",
    "BRU": "XBRU",
    "EBR": "XBRU",
    "MAD": "BMEX",
    "BME": "BMEX",
    "XMAD": "BMEX",
    "MIL": "MTAA",
    "BIT": "MTAA",
    "XMIL": "MTAA",
    "TSX": "XTSE",
    "TSE": "XTSE",
}
_FALLBACK_MIC_TO_YAHOO_SUFFIX = {
    "XNAS": "",
    "XNYS": "",
    "XSTO": "ST",
    "XCSE": "CO",
    "XHEL": "HE",
    "XOSL": "OL",
    "XETR": "DE",
    "XFRA": "F",
    "XAMS": "AS",
    "XSWX": "SW",
    "XLON": "L",
    "XPAR": "PA",
    "XBRU": "BR",
    "BMEX": "MC",
    "MTAA": "MI",
    "XTSE": "TO",
}


def _yahoo_mic_suffixes() -> Mapping[str, str]:
    """Use yfinance's MIC mapping when available, with a legacy-safe fallback."""
    try:
        from yfinance import const
    except ImportError:
        return _FALLBACK_MIC_TO_YAHOO_SUFFIX

    mapping = getattr(const, "_MIC_TO_YAHOO_SUFFIX", None)
    if not isinstance(mapping, Mapping):
        return _FALLBACK_MIC_TO_YAHOO_SUFFIX
    return {
        mic.upper(): suffix
        for mic, suffix in mapping.items()
        if isinstance(mic, str) and isinstance(suffix, str)
    }


def load_symbol_map(path: str | Path) -> dict[HoldingKey, str]:
    """Load explicit Yahoo ticker overrides keyed by `SYMBOL|EXCHANGE`."""
    try:
        raw_mapping = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise SymbolMapError(f"Invalid JSON in symbol map {path}: {error}.") from error
    except UnicodeDecodeError as error:
        raise SymbolMapError(f"Symbol map {path} must be UTF-8 encoded.") from error

    if not isinstance(raw_mapping, dict):
        raise SymbolMapError("The symbol map must be a JSON object.")

    result: dict[HoldingKey, str] = {}
    for raw_key, provider_symbol in raw_mapping.items():
        if not isinstance(raw_key, str) or not isinstance(provider_symbol, str):
            raise SymbolMapError("Symbol-map keys and values must all be strings.")
        parts = raw_key.split("|")
        if len(parts) != 2 or not all(part.strip() for part in parts):
            raise SymbolMapError(
                f"Invalid symbol-map key {raw_key!r}; expected SYMBOL|EXCHANGE."
            )
        key = (parts[0].strip().upper(), parts[1].strip().upper())
        if key in result:
            raise SymbolMapError(f"Duplicate symbol-map entry for {raw_key!r}.")
        if not provider_symbol.strip():
            raise SymbolMapError(f"Yahoo symbol for {raw_key!r} must not be empty.")
        result[key] = provider_symbol.strip()
    return result


def resolve_yahoo_symbols(
    portfolio: Portfolio,
    overrides: dict[HoldingKey, str] | None = None,
) -> dict[HoldingKey, str]:
    """Resolve portfolio tickers from supported exchange suffixes and overrides."""
    holdings = portfolio.holdings
    override_map = overrides or {}
    holding_keys = {
        (holding.symbol, holding.exchange)
        for holding in holdings
    }
    unused_overrides = sorted(set(override_map) - holding_keys)
    if unused_overrides:
        raise YahooSymbolResolutionError(
            "Yahoo symbol overrides do not match portfolio holdings: "
            + ", ".join(
                f"{symbol}/{exchange}" for symbol, exchange in unused_overrides
            )
            + "."
        )

    resolved: dict[HoldingKey, str] = {}
    mic_suffixes = _yahoo_mic_suffixes()
    known_suffixes = {suffix.upper() for suffix in mic_suffixes.values() if suffix}
    for holding in holdings:
        key = (holding.symbol, holding.exchange)
        override = override_map.get(key)
        if override is not None:
            resolved[key] = override
            continue

        exchange = holding.exchange.upper()
        mic = _EXCHANGE_ALIASES_TO_MIC.get(exchange, exchange)
        suffix = mic_suffixes.get(mic)
        if suffix is None:
            raise YahooSymbolResolutionError(
                f"Unsupported exchange {holding.exchange!r} for "
                f"{holding.symbol}; add an override with a symbol map file."
            )
        symbol = holding.symbol
        existing_suffix = symbol.rpartition(".")[2].upper() if "." in symbol else ""
        if existing_suffix not in known_suffixes and suffix:
            symbol += f".{suffix}"
        resolved[key] = symbol

    return resolved
