"""Contract tests verifying flagship README structure, local links, and embedded SVG assets."""

from __future__ import annotations

import re

from src.config import REPO_ROOT


def test_readme_contains_required_portfolio_sections_and_architecture_diagram() -> None:
    readme_path = REPO_ROOT / "README.md"
    assert readme_path.is_file()
    content = readme_path.read_text(encoding="utf-8")

    assert "```mermaid" in content
    assert "uv run python -m src.pipeline" in content
    assert "## Out-of-Time 4-System Ablation Benchmark" in content
    assert "(a) Heuristic Rule Baseline" in content
    assert "(b) Uncalibrated LightGBM" in content
    assert "(c) Calibrated Cost-Sensitive Cutoff" in content
    assert "(d) Full Calibrated + Conformal Triage Engine" in content
    assert "## Error Analysis & Trade-offs" in content


def test_readme_and_runbook_local_links_resolve_on_disk() -> None:
    link_pattern = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
    for doc_rel in ("README.md", "docs/ARCHITECTURE_AND_RUNBOOK.md"):
        doc_path = REPO_ROOT / doc_rel
        assert doc_path.is_file(), f"Missing documentation file: {doc_path}"
        text = doc_path.read_text(encoding="utf-8")
        for match in link_pattern.finditer(text):
            target = match.group(1).strip()
            if target.startswith(("http://", "https://", "#", "mailto:")):
                continue
            clean_target = target.split("#", 1)[0]
            resolved = (doc_path.parent / clean_target).resolve()
            assert resolved.exists(), f"Broken relative link '{target}' in {doc_rel}"
