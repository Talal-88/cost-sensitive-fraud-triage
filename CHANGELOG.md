# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-12-28

### Added

- **Unified End-to-End Orchestrator & Hardware Profiler (`src/pipeline.py`, `tests/test_end_to_end_pipeline.py`):** Added `python -m src.pipeline` executing Stage A through Stage D in a single command (`--mode synthetic` or `--mode ieee`) while recording per-stage wall-clock runtime and verified post-stage RSS (`514.3 MiB` peak single-process RSS across 100,000 rows in `20.60 s`).
- **Slice-Level Error Analysis & Failure-Mode Profiler (`src/evaluation/error_analysis.py`, `tests/test_error_analysis.py`):** Added out-of-time dollar-loss decomposition across missed-fraud chargebacks, legitimate false-decline margin losses, and triage ops/residual costs, plus multi-dimensional slice diagnostics across ticket tiers, cold-start vs. established cards, pre-drift vs. late concept-drift windows, and conformal capacity boundaries (verified in GitHub Actions CI).
- **Multi-Stage Containerization (`Dockerfile`, `.dockerignore`, `docker-compose.yml`, `tests/test_docker_configs.py`):** Added a non-root multi-stage `python:3.12-slim-bookworm` + `uv` production container (`libgomp1` + `6`-thread pins) and resource-capped (`cpus: 6.0`, `mem_limit: 1024m`) `pipeline-init`, `fraud-api` (`:8000`), and `fraud-console` (`:8501`) Compose services while keeping native zero-daemon `uv run` first-class.
- **Deterministic Data-Driven SVG Benchmark Charts (`src/evaluation/visuals.py`, `docs/assets/*.svg`, `tests/test_visuals.py`):** Added an XML-verified vector chart exporter generating `ablation_dollar_loss.svg`, `calibration_reliability.svg`, and `drift_and_rolling_kpis.svg` directly from materialized run artifacts.
- **Architecture Deep-Dive, IEEE-CIS CSV Runbook & Flagship README (`docs/ARCHITECTURE_AND_RUNBOOK.md`, `README.md`, `tests/test_readme_contract.py`):** Completed mathematical documentation, step-by-step Kaggle IEEE-CIS CSV ingestion instructions (`590,540` rows), Mermaid 4-stage architecture diagram, real measured 4-system ablation table, and dedicated *Error Analysis & Trade-offs* analysis.

## [0.6.0] - 2026-12-28

### Added

- **Monitoring Policy Configuration (`configs/policy.yaml`, `src/config.py`, `pyproject.toml`):** Added `streamlit`, `plotly`, and explicit `scipy` dependencies alongside validated `MonitoringConfig` thresholds (`PSI`, IQR-normalized `Wasserstein-1`, rolling replay window counts, and conformal coverage drop tolerance).
- **Zero-Daemon Statistical Drift Detector (`src/monitoring/drift.py`):** Implemented quantile-binned Population Stability Index (`PSI`), IQR-normalized `Wasserstein-1` distance, two-sample Kolmogorov-Smirnov (`KS`) tests for continuous features and calibrated fraud probabilities, and category-frequency `PSI` for categorical signals.
- **Rolling Window Business KPI & Conformal Coverage Tracker (`src/monitoring/kpis.py`):** Partitioned chronologically ordered out-of-time streams into sequential replay windows (`W1..W5`) tracking empirical fraud rate, marginal and fraud-class conformal coverage, triage queue load, realized dollar loss per 100k transactions, fraud dollars captured, and per-window score `PSI`.
- **Stage D Monitoring Pipeline CLI (`src/monitoring/pipeline.py`, `.github/workflows/ci.yml`):** Added `python -m src.monitoring.pipeline` writing `stage_d_monitoring_summary.json` and `STAGE_D_MONITORING_REPORT.md`, verified in GitHub Actions CI.
- **Interactive Streamlit Operational Console (`app/data_loader.py`, `app/charts.py`, `app/dashboard.py`):** Built a 5-tab memory-bounded risk operations console (*ROI & Capacity Simulator*, *Calibration & Conformal Sets*, *Live Triage Queue & TreeSHAP*, *Shadow Challenger v2*, *Drift & Rolling KPIs*) backed by `Polars`, `Plotly`, and `SQLite (WAL)`, verified headlessly with `streamlit.testing.v1.AppTest`.

## [0.5.0] - 2026-12-26

### Added

- **Pydantic v2 Serving Contracts (`src/serving/schemas.py`):** Added typed `/score`, `/health`, and `/metrics` request/response schemas enforcing `TreeSHAP` exclusion on `AUTO_APPROVE` decisions.
- **Selective TreeSHAP Explainer (`src/serving/explainer.py`):** Added `SelectiveTreeShapExplainer` computing C++ `TreeExplainer` attributions exclusively on `TRIAGE` and `AUTO_BLOCK` traffic and mapping top-3 positive risk drivers into plain-English analyst reason codes.
- **Zero-Daemon SQLite (WAL) Shadow Store (`src/serving/shadow.py`):** Implemented thread-safe `SQLite (WAL)` persistence for live Champion v1 vs. Shadow Challenger v2 predictions, rolling decision rates, and `p50 / p95 / p99` latency telemetry.
- **Champion-Challenger Scoring Engine (`src/serving/engine.py`, `src/models/preprocessing.py`):** Built `FraudScoringEngine` with cold-start behavioral defaults, a bit-exact single-row `Float32` fast-path encoder (`transform_single_dict`), canonical `__main__`-safe bundle loading, and fault-isolated Challenger shadow execution.
- **FastAPI Endpoints & Traffic Replay (`src/serving/app.py`, `src/serving/replay.py`):** Exposed `POST /score` (with `BackgroundTasks` shadow logging), `GET /health`, and `GET /metrics`, plus an out-of-time traffic replay CLI (`python -m src.serving.replay`) verified in GitHub Actions CI.

## [0.4.0] - 2026-12-26

### Added

- **Split-Conformal Prediction Wrapper (`src/decision/conformal.py`):** Added `mapie` (`SplitConformalClassifier`, `n_jobs <= 6`) and Mondrian class-conditional conformal quantiles fitted on the held-out `Calibration (15%)` split, emitting `{Legit}`, `{Fraud}`, and `{Legit, Fraud}` prediction sets.
- **Asymmetric Dollar-Loss Matrix & Financial Ledger (`src/decision/costs.py`):** Added vectorized expected dollar-loss calculations across `AUTO_APPROVE`, `TRIAGE`, and `AUTO_BLOCK`, analytical amount-dependent binary cutoffs, and ex-post realized chargeback, false-decline margin, and analyst review cost accounting.
- **Capacity-Capped 3-Way Conformal Triage Router (`src/decision/triage.py`):** Implemented batch priority routing selecting top `{Legit, Fraud}` transactions by expected dollar savings up to `max_daily_review_rate` (`2.0%`), plus `Policy`-split tuning of a stateless online triage benefit hurdle for single-transaction serving.
- **4-System Ablation & Pareto Frontier (`src/decision/ablation.py`, `src/decision/frontier.py`):** Added the 4-stage risk decision ablation benchmark normalized per 100,000 transactions and a review-capacity Pareto frontier sweeper.
- **Stage C Pipeline CLI & Mathematical Property Suite (`src/decision/pipeline.py`, `tests/test_decision_properties.py`):** Added `python -m src.decision.pipeline` persisting `conformal_triage_bundle.joblib`, `test_triage_decisions.parquet`, and JSON/Markdown ablation reports, verified in GitHub Actions CI alongside zero-capacity invariance and monotonic expected-loss property tests.

## [0.3.0] - 2026-12-24

### Added

- **Zero-Pandas Float32 Feature Encoder (`src/models/preprocessing.py`):** Added `TabularFeatureEncoder` mapping `Polars` frames directly to contiguous `Float32` matrices using train-only categorical vocabularies (`0.0` unseen fallback, `NaN` missing routing) while excluding `TransactionID`, `TransactionDT`, and target columns.
- **Heuristic Rule Baseline (`src/models/heuristic.py`):** Added a domain-rule fraud scorer combining high-ticket thresholds, rapid `10m`/`1h` velocity bursts, spend-ratio spikes, and device/email switch signals.
- **Regularized LightGBM Trainer (`src/models/lgbm.py`):** Implemented temporal `LightGBM` training (`n_jobs <= 6`) with chronological inner-tail PR-AUC early stopping for Champion v1 and Challenger v2 models.
- **Thread-Bounded Optuna Tuner (`src/models/tuning.py`):** Added sequential `Optuna` TPE search (`study n_jobs=1` x `LightGBM n_jobs<=6`) preventing nested OpenMP thread oversubscription.
- **3-Way Post-Hoc Probability Calibration (`src/models/calibration.py`):** Implemented Isotonic Regression, log-odds Platt scaling, and inductive Venn-ABERS multi-probability calibration fitted strictly on the held-out `Calibration (15%)` split.
- **Ranking & Calibration Diagnostics (`src/models/metrics.py`, `src/models/pipeline.py`):** Added PR-AUC, ROC-AUC, log-loss, Brier Score, uniform/quantile ECE, and reliability diagram binning, serialized `champion_bundle.joblib` and `challenger_bundle.joblib`, and added Stage B smoke verification to GitHub Actions CI.

## [0.2.0] - 2026-12-24

### Added

- **Feature Policy Configuration (`configs/policy.yaml`, `src/config.py`):** Added typed `FeaturesConfig` validating ascending rolling lookback windows (`10m`, `1h`, `24h`, `7d`), Bayesian smoothing weight, and cold-start recency gaps.
- **Causal Entity Keys & Recency Signals (`src/features/temporal.py`):** Added strict `(TransactionDT, TransactionID)` causal order checks, composite billing-account keys, `TransactionID`-isolated null sentinels, cyclical time-of-day features, and past-only entity recency gaps.
- **Past-Only Rolling Velocity (`src/features/velocity.py`):** Added microsecond tie-broken `closed='left'` `Polars` rolling transaction counts, dollar volume sums, and burst acceleration ratios across `10m`, `1h`, `24h`, and `7d` windows for card, account, and device entities.
- **Leak-Free Historical Spend Baselines (`src/features/spend.py`):** Implemented train-split-anchored Bayesian-smoothed past card and account spend means, spend ratios, prior z-scores, cents/round-dollar features, and telemetry missingness flags.
- **Entity Cardinality & Novelty (`src/features/cardinality.py`):** Added vectorized $O(N)$ past-only distinct device, email domain, and billing-region counters per card, established-profile switch flags, and cross-card device-sharing cardinality.
- **Narrow-Projection Split Materializer & Causal Auditor (`src/features/pipeline.py`, `src/features/audit.py`):** Added out-of-core feature split materialization (`python -m src.features.pipeline`), `DuckDB` output audit, CI pipeline smoke verification, and mathematical causal invariance checks (`python -m src.features.audit`) verifying prefix truncation, adversarial future mutation, and target-label independence across all 58 features.

### Fixed

- **Cross-Platform SIMD Float32 Trig Stability (`src/features/temporal.py`, `src/features/audit.py`):** Stabilized cyclical hour trigonometry in 53-bit `Float64` prior to `Float32` cast and aligned float invariance comparisons to `1e-6` ULP bounds across AVX2/SSE vector-width boundaries.

## [0.1.0] - 2026-12-24

### Added

- **Project Scaffold & Tooling:** Initialized editable `uv` package (`pyproject.toml`, `uv.lock`), strict `Ruff` lint/format rules, `pytest` configuration, `.env.example`, and an AST test prohibiting `pandas` imports across `src/`.
- **Policy Configuration & Hardware Guardrails (`configs/policy.yaml`, `src/config.py`, `src/runtime.py`):** Added `Pydantic v2` validation enforcing `1 <= n_jobs <= 6`, `< 1024 MiB` process RSS memory limits, conformal `alpha` bounds, asymmetric dollar-cost formulas, selective `TreeSHAP` decision rules, and `gc.collect()` lifecycle helpers.
- **Streaming CSV-to-Parquet Ingestion (`src/data/schemas.py`, `src/data/ingest.py`):** Built zero-Pandas `Polars` lazy CSV-to-Parquet conversion (`Float64` -> `Float32`, `Int64` -> `Int32`, Zstd compression), optional `train_identity.csv` deduplicated left-join, and deterministic chronological ordering.
- **Synthetic Payment Stream with Concept Drift (`src/data/synthetic.py`):** Implemented deterministic chronological transaction stream generation featuring recurring card entities, sequential velocity/card-testing bursts, account-takeover device/email switches, and late-window concept drift.
- **Chronological 60/15/10/15 Splitter (`src/data/splitter.py`, `src/data/pipeline.py`):** Enforced non-shuffled temporal splitting into `train` (60%), `calibration` (15%), `policy` (10%), and `test` (15%) with a `DuckDB` SQL cross-split integrity audit and unified Stage A CLI.
- **Continuous Integration (`.github/workflows/ci.yml`):** Added GitHub Actions workflow running `ruff check`, `ruff format --check`, `pytest`, and a 20,000-row Stage A synthetic pipeline smoke check.
