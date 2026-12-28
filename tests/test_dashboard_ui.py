"""Headless Streamlit AppTest integration suite verifying all 5 console tabs and interactions."""

from __future__ import annotations

from pathlib import Path

import pytest
from app.data_loader import bootstrap_demo_artifacts
from src.config import REPO_ROOT, load_policy
from streamlit.testing.v1 import AppTest

from tests.test_dashboard_components import _write_isolated_policy

DASHBOARD_FILE = REPO_ROOT / "app" / "dashboard.py"


def test_streamlit_dashboard_renders_and_handles_capacity_slider_interactively(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    policy_file = _write_isolated_policy(tmp_path)
    monkeypatch.setenv("POLICY_CONFIG_PATH", str(policy_file))

    # 1. Verify graceful uninitialized onboarding screen when artifacts do not exist yet.
    at_empty = AppTest.from_file(str(DASHBOARD_FILE), default_timeout=30)
    at_empty.run()
    assert not at_empty.exception
    assert len(at_empty.warning) == 1

    # 2. Materialize isolated demo artifacts and verify full 5-tab operational console.
    policy = load_policy(policy_file)
    bootstrap_demo_artifacts(policy=policy, n_rows=3_000, replay_limit=60)

    at = AppTest.from_file(str(DASHBOARD_FILE), default_timeout=30)
    at.run()
    assert not at.exception
    assert len(at.tabs) == 5
    assert len(at.metric) >= 12

    # 3. Adjust the review capacity slider interactively (2.0% -> 3.5%) and re-run cleanly.
    slider = at.slider(key="review_cap_pct_slider")
    slider.set_value(3.5).run()
    assert not at.exception
