"""Tests for deterministic SVG benchmark chart generation and XML validity."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

from src.config import REPO_ROOT, load_policy
from src.evaluation.visuals import export_portfolio_svgs
from src.pipeline import run_full_pipeline

from tests.test_dashboard_components import _write_isolated_policy


def test_export_portfolio_svgs_generates_valid_xml_from_run_artifacts(tmp_path: Path) -> None:
    policy_path = _write_isolated_policy(tmp_path)
    policy = load_policy(policy_path)
    run_full_pipeline(mode="synthetic", n_rows=2_400, replay_limit=30, policy=policy)

    svg_dir = tmp_path / "svg_out"
    paths = export_portfolio_svgs(policy=policy, output_dir=svg_dir)
    assert set(paths.keys()) == {"ablation", "calibration", "drift"}

    for key, svg_path in paths.items():
        assert svg_path.is_file(), f"Missing generated SVG for {key}"
        raw_xml = svg_path.read_text(encoding="utf-8")
        root = ET.fromstring(raw_xml)
        assert root.tag.endswith("svg")
        assert len(raw_xml) > 800


def test_committed_docs_assets_svgs_exist_and_parse_as_valid_xml() -> None:
    assets_dir = REPO_ROOT / "docs" / "assets"
    for filename in (
        "ablation_dollar_loss.svg",
        "calibration_reliability.svg",
        "drift_and_rolling_kpis.svg",
    ):
        svg_file = assets_dir / filename
        assert svg_file.is_file(), f"Expected portfolio chart missing: {svg_file}"
        root = ET.fromstring(svg_file.read_text(encoding="utf-8"))
        assert root.tag.endswith("svg")
