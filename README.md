# Cost-Sensitive Fraud Risk & Conformal Triage Engine

[![CI](https://github.com/Talal-88/cost-sensitive-fraud-triage/actions/workflows/ci.yml/badge.svg)](https://github.com/Talal-88/cost-sensitive-fraud-triage/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-1E40AF)
![Package Manager: uv](https://img.shields.io/badge/uv-locked-059669)
![License: MIT](https://img.shields.io/badge/license-MIT-334155)

Production payment risk engines do not classify transactions at a static `0.50` probability cutoff—they route payments across **`AUTO_APPROVE`**, **`TRIAGE`** (step-up authentication / analyst queue), and **`AUTO_BLOCK`** under asymmetric chargeback vs. false-decline dollar costs, finite review capacity, and distribution shift. This repository implements an end-to-end calibrated **`LightGBM` + Split-Conformal + Dollar-Optimal Triage** system that cuts out-of-time net financial losses by **`50.0%` (`+$324,959` saved per 100,000 transactions vs. rule baselines)** at **`2.00%` manual review load**, **`2.76 ms` median serving latency**, and **`514.3 MiB` peak single-process RAM** (`n_jobs = 6`, zero Pandas, zero background daemons).

```mermaid
flowchart LR
    subgraph StageA["Stage A — Causal Data & Features"]
        A1["IEEE-CIS CSVs or<br/>Synthetic Drift Stream"] --> A2["Polars Lazy Parquet<br/>(float32 / int32, Zstd)"]
        A2 --> A3["Chronological Split<br/>60 / 15 / 10 / 15 + DuckDB Audit"]
        A3 --> A4["58 Past-Only Signals<br/>(10m-7d Velocity, Spend, Cardinality)"]
    end

    subgraph StageB["Stage B — Modeling & Calibration"]
        A4 --> B1["Heuristic Baseline +<br/>Champion v1 & Challenger v2 LightGBM"]
        B1 --> B2["Post-Hoc Calibration<br/>(Isotonic / Platt / Venn-ABERS)"]
    end

    subgraph StageC["Stage C — Conformal Dollar Triage"]
        B2 --> C1["Split-Conformal Sets (95%)<br/>{Legit} | {Legit, Fraud} | {Fraud}"]
        C1 --> C2["Asymmetric Dollar Matrix +<br/><= 2.0% Daily Review Cap"]
        C2 --> C3["AUTO_APPROVE | TRIAGE | AUTO_BLOCK"]
    end

    subgraph StageD["Stage D — Serving, Shadow & Drift"]
        C3 --> D1["FastAPI /score + Selective TreeSHAP<br/>(TRIAGE & AUTO_BLOCK Only)"]
        D1 --> D2["Async Shadow Challenger v2<br/>(SQLite WAL Telemetry)"]
        C3 --> D3["PSI / Wasserstein Drift Alerts +<br/>5-Tab Streamlit Ops Console"]
    end
```

---

## One-Command Quickstart (`uv`)

No external servers, JVM daemons, GPU drivers, or manual 650 MB dataset downloads are required. Clone and run the entire 4-stage pipeline (`100,000` chronological transactions with late-window concept drift, `58` causal features, model training, calibration, conformal triage, `500`-transaction serving replay, and drift monitoring) in two commands:

```powershell
uv sync --dev
```

```powershell
uv run python -m src.pipeline
```

Launch the interactive 5-tab **Streamlit Risk Operations Console** (*ROI & Capacity Simulator*, *Calibration & Conformal Sets*, *Live Triage Queue & TreeSHAP*, *Shadow Challenger v2*, *Drift & Rolling KPIs*):

```powershell
uv run streamlit run app/dashboard.py
```

Start the **FastAPI Scoring Service** (`POST /score`, `GET /health`, `GET /metrics`):

```powershell
uv run uvicorn src.serving.app:app --host 127.0.0.1 --port 8000
```

> **Kaggle IEEE-CIS Fraud Detection (`590,540` rows) & Docker Compose:** Run `uv run python -m src.pipeline --mode ieee --transaction-csv data/raw/train_transaction.csv --identity-csv data/raw/train_identity.csv` or `docker compose up --build -d fraud-api fraud-console`. Full step-by-step instructions and mathematical derivations live in [docs/ARCHITECTURE_AND_RUNBOOK.md](docs/ARCHITECTURE_AND_RUNBOOK.md).

---

## Out-of-Time 4-System Ablation Benchmark

Measured on the strictly held-out chronological **`Out-of-Time Test & Drift Stream` (`15,000` transactions, `6.39%` empirical fraud rate)** following `Train (60%, 60k)`, `Calibration (15%, 15k)`, and `Policy Tuning (10%, 10k)` under the policy cost matrix (`chargeback_fee = $15.00`, `margin_rate = 10%`, `review_unit_cost = $2.50`, `residual_fraud_rate = 15%`, `max_daily_review_rate = 2.00%`):

| System Architecture | PR-AUC | Uniform ECE | Net Loss / 100k Tx ($) | Net Savings vs. Heuristic ($) | Fraud $ Captured | False Decline % | Manual Review % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **(a) Heuristic Rule Baseline @ `0.50` Cutoff** | `0.3740` | `0.01571` | `$650,491` | `+$0` | `32.9%` | `0.95%` | `0.00%` |
| **(b) Uncalibrated LightGBM @ `0.50` Cutoff** | `0.4565` | `0.06061` | `$381,319` | `+$269,172` | `65.4%` | `2.83%` | `0.00%` |
| **(c) Calibrated Cost-Sensitive Cutoff** | `0.4388` | `0.00892` | `$340,484` | `+$310,007` | `73.9%` | `7.20%` | `0.00%` |
| **(d) Full Calibrated + Conformal Triage Engine** | **`0.4388`** | **`0.00892`** | **`$325,532`** | **`+$324,959`** | **`76.1%`** | **`7.20%`** | **`2.00%`** |

![Out-of-Time 4-System Dollar-Loss Ablation](docs/assets/ablation_dollar_loss.svg)

### Why Each Architectural Layer Adds Realized Dollar Lift
1. **Heuristic Rules $\to$ Regularized LightGBM (`+$269,172` / 100k):** Captures non-linear interactions across 58 past-only behavioral features (`card_time_since_prev_tx_sec`, `card_tx_count_10m`, `card_amt_ratio_to_24h_mean`, device/email novelty), doubling fraud dollar capture from `32.9%` to `65.4%`.
2. **Static `0.50` Cutoff $\to$ Calibrated Asymmetric Cost Cutoff (`+$40,835` incremental / 100k):** Raw tree probabilities over-predict fraud (`mean_pred = 0.1245` vs. `0.0639` empirical, `ECE = 0.06061`), and a `0.50` cutoff ignores the `~11x` dollar asymmetry between approving a `$125` fraud (`$140` principal + fee lost) vs. declining a `$125` legitimate checkout (`$12.50` merchant margin lost). Post-hoc calibration reduces `ECE` by **`85.3%` (`0.06061 -> 0.00892`)**, enabling exact Bayes break-even routing $p^*(A) = \frac{0.10 A}{1.10 A + 15}$.
3. **Binary Cost Cutoff $\to$ Capacity-Capped Conformal Triage (`+$14,952` incremental / 100k):** Rather than forcing brittle binary decisions inside the conformal ambiguity region `{Legit, Fraud}`, routing the top `2.00%` highest expected-dollar-benefit transactions (`online hurdle >= $4.58`) to step-up/manual triage lifts fraud dollar capture to **`76.1%`** while achieving **`93.91%` marginal** and **`100.00%` fraud-class conformal coverage**.

![Out-of-Time Probability Calibration Reliability Curve](docs/assets/calibration_reliability.svg)

---

## Hardware, Latency & Operational Telemetry Profile

Measured end-to-end on a **Windows 11 laptop (AMD Ryzen 7 7730U 8C/16T, 16 GB RAM, integrated Radeon graphics, no CUDA GPU)** with strict `n_jobs = 6` thread pinning and `< 1,024 MiB` RSS enforcement:

| Stage / Subsystem | Command | Wall-Clock | Verified Process RSS | Key Verified Output |
| :--- | :--- | ---: | ---: | :--- |
| **Stage A1 — Data & Splits** | `python -m src.data.pipeline` | `1.01 s` | `294.1 MiB` (`163.4 MiB` standalone) | `100,000` rows (`60/15/10/15`), `DuckDB` SQL boundary audit |
| **Stage A2 — Point-in-Time Features** | `python -m src.features.pipeline` | `1.28 s` | `491.1 MiB` (`292.7 MiB` standalone) | `58` leak-free `Float32`/`Int32` signals, `0` causal leakage violators |
| **Stage B — Models & Calibration** | `python -m src.models.pipeline` | `6.04 s` | `514.3 MiB` (`300.7 MiB` standalone) | Champion (`113` trees), Challenger (`85` trees), Isotonic / Platt / Venn-ABERS |
| **Stage C — Conformal Dollar Triage** | `python -m src.decision.pipeline` | `0.79 s` | `505.7 MiB` (`202.3 MiB` standalone) | `93.91%` OOT coverage, `$4.58` online triage hurdle, 4-system ablation |
| **Stage D1 — Serving & Shadow Replay** | `python -m src.serving.replay` | `9.79 s` | `508.6 MiB` (`227.0 MiB` standalone) | `500` OOT requests: **`p50 = 2.76 ms`**, **`p95 = 8.36 ms`**, **`p99 = 9.48 ms`** |
| **Stage D2 — Drift & Rolling KPIs** | `python -m src.monitoring.pipeline` | `0.70 s` | `510.5 MiB` (`159.5 MiB` standalone) | `CRITICAL` drift alert (`ProductCD` `PSI=0.630`, `dist1` `PSI=0.551`) |
| **End-to-End Single-Process Run** | `python -m src.pipeline` | **`20.60 s`** | **`514.3 MiB` peak** | Complete Stage A $\to$ Stage D artifact materialization |
| **Streamlit Operations Console** | `streamlit run app/dashboard.py` | Interactive | **`261.4 MiB`** | 5-tab UI + live capacity slider verified via `AppTest` |

- **Selective `TreeSHAP` Efficiency:** `TreeExplainer` executed on **`10.60%`** of replayed transactions (`TRIAGE` + `AUTO_BLOCK`) and **`0.00%`** of `AUTO_APPROVE` traffic, avoiding `~89.4%` of bulk SHAP compute while delivering top-3 plain-English reason codes on every flagged transaction.
- **Fault-Isolated Shadow Challenger v2 (`SQLite WAL`):** Achieved **`95.20%` decision agreement** with Champion v1 (`OOT ROC-AUC = 0.8141` vs. Champion `0.8073`) with zero impact on foreground `/score` responses.

![Stage D Feature Drift PSI and Rolling OOT Windows](docs/assets/drift_and_rolling_kpis.svg)

---

## Error Analysis & Trade-offs

Running `uv run python -m src.evaluation.error_analysis` (`86.2 MiB` RSS) decomposes the `$48,829.79` realized out-of-time loss (`$325,532` per 100k transactions across `15,000` OOT payments and `958` ground-truth frauds) into concrete failure slices and architectural trade-offs:

### 1. Realized Dollar-Loss Decomposition (`test` Split)

| Cost / Failure Mode | OOT Events | Mean Ticket ($) | Mean `p_hat` | Realized Cost ($) | Share of Total Loss |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Missed Fraud (`AUTO_APPROVE` on Fraud)** | `368` | `$81.01` | `0.0258` | `$35,330.73` | **`72.4%`** |
| **False Declines (`AUTO_BLOCK` on Legit)** | `1,011` | `$124.68` | `0.2668` | `$12,604.97` | **`25.8%`** |
| **Triage Ops + Residual Slip-Through (`TRIAGE`)** | `300` (`17` fraud) | — | — | `$894.09` | **`1.8%`** |

### 2. Documented Failure Slices
- **Low-Signature "Stealth" Fraud & Ticket-Size Triage Economics:** The `368` missed frauds carry a mean calibrated probability of `p_hat = 0.0258` on an `$81.01` average ticket—below both the automated Bayes break-even cutoff (`p*($81.01) = 7.78%`) and the `$2.50` human review fee break-even. Across ticket tiers, the optimizer allocates **`0.00%` `TRIAGE`** to `Micro (< $25)` and `Standard ($25 - $100)` transactions (`73.3%` of volume, where `$2.50` review cost exceeds expected loss reduction) and concentrates **`65.41%` of `High-Ticket (>= $300)`** and **`4.69%` of `Elevated ($100 - $300)`** traffic into `TRIAGE`, capturing **`80.0%–83.4%`** of high-ticket fraud dollars.
- **Cold-Start Card Vulnerability (`card_is_first_tx == 1`):** First-seen cards lack prior entity velocity and historical spend baselines, relying on Bayesian train priors (`m = 5.0`) and device/email signals. Consequently, cold-start cards experience a **`24.00%` false decline rate** and **`78.18%` conformal coverage** (though capturing `100.0%` of cold-start fraud dollars), compared to **`7.14%` false declines** and **`93.97%` conformal coverage** on established cards (`>= 1` prior transaction).
- **Late-Window Concept Drift Degradation:** Splitting the chronological OOT stream in half shows empirical fraud rising from `6.16%` (*Early Pre-Drift Half*, `mean_pred = 6.29%`) to `6.61%` (*Late Concept-Drift Half*, `mean_pred = 5.94%`). Under-prediction on novel `ProductCD` (`PSI = 0.6298`) and billing-distance `dist1` (`PSI = 0.5510`, `norm_W1 = 1.372`) patterns reduces fraud dollar capture from **`78.5%` $\to$ `73.7%`** and increases realized net loss by **`+$43,030` per 100k transactions** (`$304,017` $\to$ `$347,047`), which is why Stage D triggers a `CRITICAL` recalibration alert.

### 3. Key Engineering Trade-offs & Limitations
- **Mondrian Class-Conditional Set Width vs. Capacity Filtering:** Enforcing `>= 95%` coverage *independently* on rare fraud (`~5.8%` base rate) via Mondrian split-conformal lowers the fraud-inclusion threshold to `p_hat >= 0.0153`, placing `90.0%` of OOT transactions into `{Legit, Fraud}` while guaranteeing **`100.00%` OOT fraud-class coverage** and **`$0` fraud loss on singleton `{Legit}`**. Conformal sets alone would overwhelm human reviewers; pairing `{Legit, Fraud}` with expected-dollar-benefit ranking (`<= 2.00%` cap) provides the required economic filter. (`mapie_lac` marginal conformal sets are also supported in `configs/policy.yaml` for narrower ambiguity bands at lower fraud-class recall.)
- **Isotonic Step Tying vs. Log-Odds Platt Scaling:** Isotonic Regression (`ECE = 0.00892`) introduces piecewise-constant probability plateaus that slightly lower `PR-AUC` (`0.4565 -> 0.4388`), whereas Log-Odds Platt Scaling preserves strict monotonic ranking (`PR-AUC = 0.4565`) with even lower `ECE = 0.00560` on this stream. All three calibrators (`isotonic`, `platt`, `venn_abers`) are persisted inside every `ModelBundle` and hot-swappable via `configs/policy.yaml`.
- **Delayed Label Feedback in Live Payment Rails:** Feature and score `PSI` / `Wasserstein-1` drift alerts fire immediately on unlabeled live traffic, whereas rolling realized dollar loss and empirical conformal coverage require matured chargeback labels (`30–90` days in card networks) or step-up authentication failure proxies.

---

## Testing, Causal Leakage Audits & Code Quality

Run Ruff linting, formatting checks, the mathematical zero-leakage feature audit, and the full 95+ test suite (`pytest` + `FastAPI TestClient` + headless `Streamlit AppTest`):

```powershell
uv run ruff check .
```

```powershell
uv run ruff format --check .
```

```powershell
uv run python -m src.features.audit
```

```powershell
uv run pytest -v
```

---

## Repository Structure

```text
configs/policy.yaml                # Validated hardware caps, split ratios, conformal alpha & dollar costs
docs/ARCHITECTURE_AND_RUNBOOK.md   # Math specification, IEEE-CIS CSV guide & Docker Compose runbook
docs/assets/                       # Data-driven SVG benchmark charts generated from 100k run artifacts
src/config.py                      # Pydantic v2 policy schema & constraint validators (n_jobs <= 6)
src/runtime.py                     # Thread-pool pinning, gc.collect(), and < 1,024 MiB RSS checks
src/pipeline.py                    # Unified one-command Stage A -> Stage D orchestrator & profiler
src/data/                          # Polars CSV-to-Parquet downcaster, synthetic drift stream & DuckDB splitter
src/features/                      # 58 point-in-time behavioral features & causal prefix-invariance auditor
src/models/                        # Heuristic baseline, LightGBM trainer, Optuna tuner & 3-way calibration
src/decision/                      # Split-conformal wrapper (MAPIE / Mondrian), cost matrix & 2% triage router
src/serving/                       # FastAPI service, selective TreeSHAP explainer, SQLite WAL shadow router
src/monitoring/                    # PSI / Wasserstein-1 / KS drift detector & rolling window KPI tracker
src/evaluation/                    # Slice-level error analysis profiler & deterministic SVG chart exporter
app/                               # 5-tab Streamlit operations console & live capacity what-if simulator
tests/                             # Leakage, conformal math, API resilience, Docker & AppTest test suite
Dockerfile                         # Multi-stage non-root Python 3.12 + uv production container
docker-compose.yml                 # Resource-bounded (6 CPU, 1024m) fraud-api + fraud-console stack
.github/workflows/ci.yml           # GitHub Actions CI (Ruff + Pytest + Stage A->D synthetic smoke checks)
```

## License

MIT License. See [LICENSE](LICENSE).
