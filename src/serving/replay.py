"""Out-of-time transaction replay CLI benchmarking single-row latency, SHAP, and Shadow v2."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import polars as pl
from pydantic import BaseModel, ConfigDict

from src.config import EnginePolicy, load_policy
from src.runtime import check_ram_budget, release_memory
from src.serving.engine import FraudScoringEngine
from src.serving.schemas import MetricsResponse, ScoreRequest

_CORE_REQUEST_FIELDS: frozenset[str] = frozenset(
    {
        "TransactionID",
        "TransactionDT",
        "TransactionAmt",
        "ProductCD",
        "card1",
        "card2",
        "card4",
        "card6",
        "addr1",
        "dist1",
        "P_emaildomain",
        "DeviceType",
        "DeviceInfo",
        "C1",
        "C2",
        "D1",
        "M4",
    }
)
_EXCLUDED_REPLAY_FIELDS: frozenset[str] = frozenset({"isFraud"})


class ReplayBenchmarkReport(BaseModel):
    """Measured latency, selective TreeSHAP, and shadow comparison summary from traffic replay."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    replayed_count: int
    shap_explained_count: int
    shap_skipped_count: int
    metrics: MetricsResponse
    rss_mb: float


def row_dict_to_score_request(row: dict[str, Any]) -> ScoreRequest:
    """Convert a feature-enriched Parquet row dictionary into a typed ScoreRequest."""
    core_kwargs: dict[str, Any] = {}
    context: dict[str, float | int | str | None] = {}

    for key, val in row.items():
        if key in _EXCLUDED_REPLAY_FIELDS or key.startswith("_"):
            continue
        if key in _CORE_REQUEST_FIELDS:
            if val is not None:
                core_kwargs[key] = val
        else:
            context[key] = val

    core_kwargs["behavioral_context"] = context
    return ScoreRequest.model_validate(core_kwargs)


def run_traffic_replay(
    *,
    policy: EnginePolicy | None = None,
    engine: FraudScoringEngine | None = None,
    source_parquet: Path | None = None,
    limit: int = 500,
    reset_shadow_db: bool = True,
    report_output: Path | None = None,
) -> ReplayBenchmarkReport:
    """Replay chronological out-of-time transactions through Champion + Shadow Challenger."""
    if limit < 1:
        msg = f"limit must be >= 1, got {limit}"
        raise ValueError(msg)

    active_policy = policy or load_policy()
    resolved = active_policy.paths.resolve_under()
    active_engine = engine or FraudScoringEngine.from_artifacts(policy=active_policy)

    parquet_file = source_parquet or (resolved.features_dir / "test.parquet")
    if not parquet_file.is_file():
        msg = (
            f"Replay source Parquet not found: {parquet_file}. "
            "Run `uv run python -m src.features.pipeline` first."
        )
        raise FileNotFoundError(msg)

    if reset_shadow_db:
        active_engine.shadow_store.clear()

    # Read tail slice of out-of-time test stream (contains late-window drift traffic).
    total_rows = int(pl.scan_parquet(parquet_file).select(pl.len()).collect().item())
    slice_len = min(limit, total_rows)
    start_offset = max(0, total_rows - slice_len)
    replay_df = pl.scan_parquet(parquet_file).slice(start_offset, slice_len).collect()

    start_explained = active_engine.explainer.explained_count
    start_skipped = active_engine.explainer.skipped_count

    for row in replay_df.iter_rows(named=True):
        req = row_dict_to_score_request(row)
        active_engine.score_and_log_sync(req)

    explained_delta = active_engine.explainer.explained_count - start_explained
    skipped_delta = active_engine.explainer.skipped_count - start_skipped

    del replay_df
    release_memory()
    rss_mb = check_ram_budget(active_policy.hardware.max_ram_mb)

    metrics = active_engine.rolling_metrics(window_size=max(slice_len, 1))
    report = ReplayBenchmarkReport(
        replayed_count=slice_len,
        shap_explained_count=explained_delta,
        shap_skipped_count=skipped_delta,
        metrics=metrics,
        rss_mb=rss_mb,
    )

    out_path = report_output or (resolved.artifacts_dir / "serving_replay_report.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return report


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Replay out-of-time test traffic through Champion + Shadow Challenger."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=500,
        help="Number of chronological out-of-time transactions to replay.",
    )
    parser.add_argument(
        "--source-parquet",
        type=Path,
        default=None,
        help="Optional feature-enriched Parquet source (defaults to data/features/test.parquet).",
    )
    parser.add_argument(
        "--keep-existing",
        action="store_true",
        help="Append to existing SQLite shadow store instead of clearing prior replay rows.",
    )
    parser.add_argument("--policy", type=Path, default=None)
    return parser


def main() -> None:
    args = _build_arg_parser().parse_args()
    policy = load_policy(args.policy)
    report = run_traffic_replay(
        policy=policy,
        source_parquet=args.source_parquet,
        limit=args.limit,
        reset_shadow_db=(not args.keep_existing),
    )
    m = report.metrics
    print(
        f"Replayed {report.replayed_count:,} OOT transactions "
        f"(RSS {report.rss_mb:.1f} MiB | p50={m.p50_latency_ms:.2f}ms, "
        f"p95={m.p95_latency_ms:.2f}ms, p99={m.p99_latency_ms:.2f}ms):"
    )
    print(
        f"  - Decisions : APPROVE={m.approve_rate * 100:5.1f}% | "
        f"TRIAGE={m.triage_rate * 100:4.2f}% | "
        f"BLOCK={m.block_rate * 100:5.2f}%"
    )
    print(
        f"  - TreeSHAP  : invoked on {report.shap_explained_count:,}/{report.replayed_count:,} "
        f"({m.selective_shap_rate * 100:5.2f}%), skipped {report.shap_skipped_count:,} AUTO_APPROVE"
    )
    print(
        f"  - Shadow v2 : agreement={m.shadow.decision_agreement_rate * 100:5.2f}% | "
        f"mean |p_v2 - p_v1|={m.shadow.mean_abs_prob_diff:.4f}"
    )


if __name__ == "__main__":
    main()
