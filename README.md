# Cost-Sensitive Fraud Risk & Conformal Triage Engine

Payment risk systems do not classify transactions at a static `0.5` probability cutoff—they route payments across **`AUTO_APPROVE`**, **`TRIAGE`** (step-up authentication / manual review), and **`AUTO_BLOCK`** under asymmetric dollar costs, uncertainty bounds, and daily analyst capacity caps. This repository implements an end-to-end risk decision engine engineered to run natively on a 16 GB laptop (`< 1 GB` peak RAM, `n_jobs = 6`, zero background daemons).

```mermaid
flowchart LR
    A["IEEE-CIS CSVs / Synthetic Drift Stream"] --> B["Polars Zstd Parquet (float32 / int32)"]
    B --> C["Strict Chronological Split (60 / 15 / 10 / 15)"]
    C --> D["DuckDB Cross-Split Integrity Audit"]
    D --> E["Polars Point-in-Time Features (58 Signals)"]
    E --> F["Calibration & Conformal Triage"]
```

## Hardware & Systems Guardrails

1. **Zero-Pandas out-of-core ingestion:** Raw CSVs are stream-converted to Zstd-compressed `.parquet` (`float64` -> `float32`, `int64` -> `int32`) lazily via `Polars` and audited via `DuckDB` SQL queries.
2. **Hard CPU thread cap:** Thread pools (`POLARS_MAX_THREADS`, `OMP_NUM_THREADS`, model `n_jobs`) are strictly capped at `6` (validated by `Pydantic v2` in `configs/policy.yaml`; `-1` is rejected) so 2 physical cores remain free on an 8-core CPU.
3. **Explicit memory reclamation:** Pipeline stages explicitly delete intermediate frames, run `gc.collect()`, and enforce `< 1024 MiB` process RSS budgets (`psutil`).

## Quickstart (PowerShell / Cross-Platform `uv`)

Install locked dependencies:

```powershell
uv sync --dev
```

Generate the 100,000-transaction chronological synthetic payment stream (with injected late-window concept drift) and materialize the `60 / 15 / 10 / 15` temporal splits:

```powershell
uv run python -m src.data.pipeline --mode synthetic --n-rows 100000
```

Or stream-convert raw Kaggle IEEE-CIS CSVs (`train_transaction.csv` + optional `train_identity.csv`) directly to downcast `.parquet` splits:

```powershell
uv run python -m src.data.pipeline --mode ieee --transaction-csv data/raw/train_transaction.csv --identity-csv data/raw/train_identity.csv
```

Materialize the 58 leak-free point-in-time behavioral features (`10m / 1h / 24h / 7d` rolling velocities, Bayesian-smoothed historical spend ratios, entity recency, and device/email/region cardinalities) across all splits:

```powershell
uv run python -m src.features.pipeline
```

Train the Stage B heuristic baseline, regularized `LightGBM` (`n_jobs = 6`) Champion v1 & Challenger v2 models, and post-hoc probability calibrators (`Isotonic`, `Platt`, `Venn-ABERS`):

```powershell
uv run python -m src.models.pipeline
```

Run Stage C split-conformal calibration (`MAPIE` + Mondrian class-conditional sets), `<= 2.0%` capacity-capped dollar-loss triage, and the 4-system out-of-time ablation benchmark:

```powershell
uv run python -m src.decision.pipeline
```

Replay out-of-time transactions through the Stage D Champion + Shadow Challenger scoring engine (populating `artifacts/shadow_predictions.sqlite3` and measuring single-request `p50 / p95 / p99` latency + selective `TreeSHAP` rate):

```powershell
uv run python -m src.serving.replay --limit 500
```

Run Stage D out-of-time feature/score drift detection (`PSI`, normalized `Wasserstein-1`, `KS`) and chronological rolling window KPI evaluation:

```powershell
uv run python -m src.monitoring.pipeline
```

Launch the interactive `Streamlit` Triage, Calibration, Shadow & Drift Console:

```powershell
uv run streamlit run app/dashboard.py
```

Start the `FastAPI` scoring service (`POST /score`, `GET /health`, `GET /metrics`):

```powershell
uv run uvicorn src.serving.app:app --host 127.0.0.1 --port 8000
```

Run lint, format verification, and unit tests:

```powershell
uv run ruff check .
```

```powershell
uv run ruff format --check .
```

```powershell
uv run pytest -v
```

## Stage A Chronological Split Verification (Measured Run)

Measured on a 100,000-row synthetic stream (`seed = 42`, Windows 11, Ryzen 7 7730U, peak verified process RSS `163.4 MiB`):

| Split Window | Share | Rows | Fraud Rate | `TransactionDT` Range (s) | Role |
| :--- | ---: | ---: | ---: | :--- | :--- |
| `train` | 60.0% | 60,000 | 5.56% | `[86,400, 4,750,211]` | Model fitting |
| `calibration` | 15.0% | 15,000 | 5.80% | `[4,750,306, 5,915,999]` | Post-hoc probability calibration & conformal quantiles |
| `policy` | 10.0% | 10,000 | 5.75% | `[5,916,030, 6,695,308]` | Dollar-cost & review-capacity threshold tuning |
| `test` | 15.0% | 15,000 | 6.39% | `[6,695,377, 7,859,365]` | Out-of-time evaluation & injected concept-drift stream |

## Repository Structure

```text
configs/policy.yaml         # Validated hardware caps, split ratios, conformal alpha, and dollar costs
src/config.py               # Pydantic v2 policy schema & constraint validators
src/runtime.py              # Thread-pool pinning, gc.collect(), and RSS memory budget checks
src/data/schemas.py         # Canonical schema contracts & lazy Parquet health summaries
src/data/ingest.py          # Streaming CSV-to-Parquet converter (float32/int32 downcasting)
src/data/synthetic.py       # Deterministic payment stream generator with late-window concept drift
src/data/splitter.py        # Strict 60/15/10/15 chronological splitter + DuckDB SQL audit
src/data/pipeline.py        # Unified Stage A CLI entrypoint (synthetic & IEEE-CIS modes)
src/features/temporal.py    # Causal entity keys, cyclical time, and point-in-time recency gaps
src/features/velocity.py    # Past-only 10m/1h/24h/7d rolling velocity & burst acceleration
src/features/spend.py       # Train-anchored Bayesian historical spend ratios, z-scores, missingness
src/features/cardinality.py # Past-only device/email/region distinct counts & switch flags
src/features/pipeline.py    # Narrow-projection out-of-core feature materializer CLI
src/features/audit.py       # Mathematical prefix/future-perturbation causal leakage verifier
src/models/preprocessing.py # Zero-Pandas Polars-to-Float32 encoder with train-only vocabularies
src/models/heuristic.py     # Transparent domain-rule fraud risk baseline
src/models/lgbm.py          # Regularized LightGBM trainer (n_jobs<=6, temporal early stopping)
src/models/tuning.py        # Thread-bounded sequential Optuna hyperparameter search
src/models/calibration.py   # Post-hoc Isotonic, log-odds Platt, and Venn-ABERS calibrators
src/models/metrics.py       # PR-AUC, ROC-AUC, Brier Score, uniform/quantile ECE & reliability bins
src/models/pipeline.py      # Unified Stage B training, calibration & artifact registry CLI
src/decision/conformal.py   # Split-conformal set wrapper (MAPIE LAC & Mondrian class-conditional)
src/decision/costs.py       # Asymmetric expected dollar-loss matrix & ex-post realized ledger
src/decision/triage.py      # Capacity-capped (<=2.0%) 3-way triage router & Policy hurdle tuner
src/decision/ablation.py    # 4-system ablation benchmark normalized per 100k transactions
src/decision/frontier.py    # Review-capacity Pareto ROI frontier analyzer
src/decision/pipeline.py    # Unified Stage C decision bundle & ablation report CLI
src/serving/schemas.py      # Pydantic v2 contracts (/score, /health, /metrics)
src/serving/explainer.py    # Selective TreeSHAP reason mapper (TRIAGE & AUTO_BLOCK only)
src/serving/shadow.py       # Zero-daemon SQLite (WAL) Champion/Challenger shadow store
src/serving/engine.py       # Champion-Challenger inference & conformal routing coordinator
src/serving/app.py          # FastAPI service with lifespan loading & BackgroundTasks shadow log
src/serving/replay.py       # Out-of-time traffic replay & latency benchmark CLI
src/monitoring/drift.py     # PSI, normalized Wasserstein-1, KS & categorical drift alerts
src/monitoring/kpis.py      # Rolling chronological window dollar & conformal KPI tracker
src/monitoring/pipeline.py  # Unified Stage D drift & KPI monitoring CLI
app/data_loader.py          # Artifact state loader & live capacity what-if simulator
app/charts.py               # Accessible fintech Plotly figure builders
app/dashboard.py            # Interactive Streamlit triage, SHAP, shadow & drift console
tests/                      # Pytest + headless Streamlit AppTest suite
.github/workflows/ci.yml    # GitHub Actions CI (Ruff + Pytest + synthetic pipeline smoke test)
```

## License

MIT License. See [LICENSE](LICENSE).
