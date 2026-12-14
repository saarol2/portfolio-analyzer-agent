"""External data: portfolio CSV, Yahoo Finance providers and the cache over them."""

from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Sequence, TypeVar

_T = TypeVar("_T")
_R = TypeVar("_R")


def map_bounded(fn: Callable[[_T], _R], items: Sequence[_T], *, max_workers: int = 4) -> list[_R]:
    """Run ``fn`` over ``items``, using a bounded thread pool when there are multiple items."""
    if len(items) <= 1 or max_workers <= 1:
        return [fn(item) for item in items]
    with ThreadPoolExecutor(max_workers=min(max_workers, len(items))) as pool:
        return list(pool.map(fn, items))


def optional_text(value: object) -> str | None:
    """Return a stripped non-empty string, or None."""
    if not isinstance(value, str):
        return None
    return value.strip() or None


def normalize_currency_code(currency: str, *, error_cls: type[Exception] = ValueError) -> str:
    """Validate and uppercase a 3-letter ISO currency code."""
    normalized = currency.strip().upper()
    if len(normalized) != 3 or not normalized.isalpha():
        raise error_cls(f"Invalid currency code: {currency!r}.")
    return normalized
