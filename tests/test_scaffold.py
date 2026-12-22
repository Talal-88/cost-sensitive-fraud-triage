"""Package scaffold and dependency constraint checks."""

from __future__ import annotations

import ast
from pathlib import Path

import src

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_package_version() -> None:
    assert src.__version__ == "0.1.0"


def test_expected_package_layout_exists() -> None:
    expected_dirs = [
        REPO_ROOT / "src" / "data",
        REPO_ROOT / "src" / "features",
        REPO_ROOT / "src" / "models",
        REPO_ROOT / "src" / "decision",
        REPO_ROOT / "src" / "serving",
        REPO_ROOT / "src" / "monitoring",
        REPO_ROOT / "app",
        REPO_ROOT / "tests",
    ]
    for directory in expected_dirs:
        assert directory.is_dir(), f"Missing expected directory: {directory}"


def test_no_pandas_imported_in_source() -> None:
    """Enforce hardware rule #1: never import pandas inside src/."""
    for py_file in (REPO_ROOT / "src").rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] != "pandas", (
                        f"Forbidden pandas import in {py_file}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                assert node.module.split(".")[0] != "pandas", (
                    f"Forbidden pandas import in {py_file}"
                )
