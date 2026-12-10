"""Finnish-style date display. Dates stay ``datetime.date`` (ISO) internally."""

from datetime import date

FINNISH_DATE_FORMAT = "%d.%m.%Y"


def format_date_fi(value: date) -> str:
    """10 June 2026 -> ``10.06.2026``."""
    return value.strftime(FINNISH_DATE_FORMAT)


def format_period_fi(start: date, end: date) -> str:
    """``10.06.2026–10.12.2026`` (en dash)."""
    return f"{format_date_fi(start)}–{format_date_fi(end)}"
