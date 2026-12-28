"""Slice-level error analysis and failure-mode profiling utilities."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.evaluation.error_analysis import (
        ErrorAnalysisReport,
        ErrorModeBreakdown,
        SlicePerformanceRow,
        run_error_analysis,
    )

__all__ = [
    "ErrorAnalysisReport",
    "ErrorModeBreakdown",
    "SlicePerformanceRow",
    "run_error_analysis",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from src.evaluation import error_analysis

        return getattr(error_analysis, name)
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)
