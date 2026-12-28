"""Static contract tests for Dockerfile, .dockerignore, and docker-compose.yml."""

from __future__ import annotations

import yaml
from src.config import REPO_ROOT


def test_dockerfile_enforces_multistage_uv_nonroot_and_thread_caps() -> None:
    dockerfile = REPO_ROOT / "Dockerfile"
    assert dockerfile.is_file()
    content = dockerfile.read_text(encoding="utf-8")

    assert "FROM python:3.12-slim-bookworm AS builder" in content
    assert "FROM python:3.12-slim-bookworm AS runtime" in content
    assert "uv sync --frozen" in content
    assert "libgomp1" in content
    assert "USER appuser" in content
    for thread_var in (
        "POLARS_MAX_THREADS=6",
        "OMP_NUM_THREADS=6",
        "MKL_NUM_THREADS=6",
        "OPENBLAS_NUM_THREADS=6",
        "NUMEXPR_MAX_THREADS=6",
    ):
        assert thread_var in content
    assert "HEALTHCHECK" in content
    assert "src.serving.app:app" in content


def test_dockerignore_excludes_secrets_venvs_and_large_binaries() -> None:
    dockerignore = REPO_ROOT / ".dockerignore"
    assert dockerignore.is_file()
    lines = {
        line.strip()
        for line in dockerignore.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    for required_pattern in (
        ".git",
        ".venv",
        ".env",
        "data/",
        "artifacts/",
        "*.parquet",
        "*.csv",
        "*.sqlite3",
    ):
        assert required_pattern in lines


def test_docker_compose_defines_resource_bounded_api_and_console_services() -> None:
    compose_file = REPO_ROOT / "docker-compose.yml"
    assert compose_file.is_file()
    spec = yaml.safe_load(compose_file.read_text(encoding="utf-8"))
    assert isinstance(spec, dict)
    services = spec.get("services", {})
    assert {"pipeline-init", "fraud-api", "fraud-console"}.issubset(services.keys())

    for svc_name in ("pipeline-init", "fraud-api", "fraud-console"):
        svc = services[svc_name]
        assert str(svc.get("cpus")) == "6.0"
        assert svc.get("mem_limit") == "1024m"

    assert "8000:8000" in services["fraud-api"]["ports"]
    assert "8501:8501" in services["fraud-console"]["ports"]
