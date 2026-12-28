"""Integration tests for the unified Stage A -> Stage D end-to-end orchestrator."""

from __future__ import annotations

from pathlib import Path

from src.config import load_policy
from src.pipeline import EndToEndBenchmarkReport, _build_arg_parser, run_full_pipeline

from tests.test_dashboard_components import _write_isolated_policy


def test_unified_pipeline_executes_all_stages_within_ram_budget(tmp_path: Path) -> None:
    policy_path = _write_isolated_policy(tmp_path)
    policy = load_policy(policy_path)

    report = run_full_pipeline(
        mode="synthetic",
        n_rows=2_500,
        replay_limit=40,
        policy=policy,
    )

    assert isinstance(report, EndToEndBenchmarkReport)
    assert report.total_rows == 2_500
    assert report.engineered_feature_count == 58
    assert report.n_jobs == policy.hardware.n_jobs
    assert report.peak_stage_rss_mb <= float(policy.hardware.max_ram_mb)
    assert report.total_duration_seconds > 0.0
    assert len(report.stages) == 6
    assert [s.stage_id for s in report.stages] == [
        "stage_a_data",
        "stage_a_features",
        "stage_b_models",
        "stage_c_decision",
        "stage_d_replay",
        "stage_d_monitoring",
    ]

    eval_dir = policy.paths.resolve_under().artifacts_dir / "evaluation"
    json_path = eval_dir / "end_to_end_benchmark.json"
    md_path = eval_dir / "END_TO_END_BENCHMARK.md"
    assert json_path.is_file()
    assert md_path.is_file()

    reloaded = EndToEndBenchmarkReport.model_validate_json(json_path.read_text(encoding="utf-8"))
    assert reloaded.total_rows == 2_500
    assert "Stage-by-Stage Runtime & Memory Profile" in md_path.read_text(encoding="utf-8")


def test_unified_pipeline_cli_arg_parser_defaults() -> None:
    parser = _build_arg_parser()
    parsed = parser.parse_args([])
    assert parsed.mode == "synthetic"
    assert parsed.n_rows == 100_000
    assert parsed.replay_limit == 500
    assert parsed.tune_trials == 0
    assert parsed.transaction_csv is None
