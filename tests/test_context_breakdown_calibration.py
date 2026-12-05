"""Regression tests for provider-calibrated context breakdowns."""

from __future__ import annotations

from apodex.usage import ContextBreakdown

_BUCKETS = (
    "system",
    "tool_definitions",
    "conversation",
    "tool_calls",
    "tool_results",
    "summarized",
    "other",
)


def _total(breakdown: ContextBreakdown) -> int:
    return sum(getattr(breakdown, name) for name in _BUCKETS)


def test_calibration_keeps_every_bucket_non_negative() -> None:
    """Independent rounding must not push a displayed category below zero."""
    snapshot = ContextBreakdown(
        system=0,
        tool_definitions=0,
        conversation=1,
        tool_calls=1,
        tool_results=1,
        summarized=0,
        other=0,
        total=3,
    )

    calibrated = snapshot.calibrated(2)

    assert calibrated.total == 2
    assert _total(calibrated) == 2
    assert all(getattr(calibrated, name) >= 0 for name in _BUCKETS)
    categories = dict(calibrated.display_categories())
    assert all(value >= 0 for value in categories.values())


def test_calibration_distributes_the_exact_provider_total() -> None:
    """Scaling down must still add up to the provider's reported token count."""
    snapshot = ContextBreakdown(
        system=1,
        tool_definitions=1,
        conversation=1,
        tool_calls=1,
        tool_results=1,
        summarized=1,
        other=1,
        total=7,
    )

    calibrated = snapshot.calibrated(4)

    assert calibrated.total == 4
    assert _total(calibrated) == 4
    assert all(getattr(calibrated, name) >= 0 for name in _BUCKETS)
