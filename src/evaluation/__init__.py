"""Slice-level error analysis, failure-mode profiling, and SVG benchmark exporters."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.evaluation.error_analysis import (
        ErrorAnalysisReport,
        ErrorModeBreakdown,
        SlicePerformanceRow,
        run_error_analysis,
    )
    from src.evaluation.visuals import export_portfolio_svgs

__all__ = [
    "ErrorAnalysisReport",
    "ErrorModeBreakdown",
    "SlicePerformanceRow",
    "export_portfolio_svgs",
    "run_error_analysis",
]


def __getattr__(name: str) -> Any:
    if name == "export_portfolio_svgs":
        from src.evaluation.visuals import export_portfolio_svgs

        return export_portfolio_svgs
    if name in __all__:
        from src.evaluation import error_analysis

        return getattr(error_analysis, name)
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)
