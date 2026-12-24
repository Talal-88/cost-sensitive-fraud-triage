# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-24

### Added

- **Project Scaffold & Tooling:** Initialized editable `uv` package (`pyproject.toml`, `uv.lock`), strict `Ruff` lint/format rules, `pytest` configuration, `.env.example`, and an AST test prohibiting `pandas` imports across `src/`.
- **Policy Configuration & Hardware Guardrails (`configs/policy.yaml`, `src/config.py`, `src/runtime.py`):** Added `Pydantic v2` validation enforcing `1 <= n_jobs <= 6`, `< 1024 MiB` process RSS memory limits, conformal `alpha` bounds, asymmetric dollar-cost formulas, selective `TreeSHAP` decision rules, and `gc.collect()` lifecycle helpers.
- **Streaming CSV-to-Parquet Ingestion (`src/data/schemas.py`, `src/data/ingest.py`):** Built zero-Pandas `Polars` lazy CSV-to-Parquet conversion (`Float64` -> `Float32`, `Int64` -> `Int32`, Zstd compression), optional `train_identity.csv` deduplicated left-join, and deterministic chronological ordering.
- **Synthetic Payment Stream with Concept Drift (`src/data/synthetic.py`):** Implemented deterministic chronological transaction stream generation featuring recurring card entities, sequential velocity/card-testing bursts, account-takeover device/email switches, and late-window concept drift.
- **Chronological 60/15/10/15 Splitter (`src/data/splitter.py`, `src/data/pipeline.py`):** Enforced non-shuffled temporal splitting into `train` (60%), `calibration` (15%), `policy` (10%), and `test` (15%) with a `DuckDB` SQL cross-split integrity audit and unified Stage A CLI.
- **Continuous Integration (`.github/workflows/ci.yml`):** Added GitHub Actions workflow running `ruff check`, `ruff format --check`, `pytest`, and a 20,000-row Stage A synthetic pipeline smoke check.
