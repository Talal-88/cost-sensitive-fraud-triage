# Cost-Sensitive Fraud Risk & Conformal Triage Engine

Production-style payment fraud decision engine combining out-of-core `Polars`/`DuckDB` data processing, calibrated gradient boosting, split-conformal uncertainty sets, and capacity-constrained dollar-loss triage (`AUTO_APPROVE`, `TRIAGE`, `AUTO_BLOCK`).

## Hardware & Engineering Guardrails

- **Out-of-core data processing:** Raw CSVs are stream-converted into Zstd-compressed `.parquet` (`float64` -> `float32`, `int64` -> `int32`) using `Polars` and `DuckDB` with zero `pandas` ingestion and `< 1 GB` peak RAM.
- **CPU thread cap:** Parallel jobs are strictly capped at `n_jobs = 6` across training and evaluation to preserve responsiveness on 8-core workstations without thermal throttling.
- **Zero-daemon native stack:** Managed entirely via `uv` (`pyproject.toml`) with embedded `DuckDB` / `SQLite` storage.

## Quickstart

```powershell
uv sync --dev
```

```powershell
uv run ruff check .
```

```powershell
uv run pytest
```
