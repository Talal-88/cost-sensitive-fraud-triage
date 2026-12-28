# Architecture Deep-Dive & Operational Runbook

This document details the mathematical formulations, hardware-constrained systems design, and step-by-step execution runbooks (including raw Kaggle **IEEE-CIS Fraud Detection** CSV ingestion and **Docker Compose** deployment) for the **Cost-Sensitive Fraud Risk & Conformal Triage Engine**.

---

## 1. Step-by-Step Runbook: Kaggle IEEE-CIS Fraud Detection Dataset

The engine ships with a deterministic synthetic stream (`--mode synthetic`) so CI and reviewers can run the entire repository in one command with zero manual downloads. When you are ready to run the full **590,540-transaction Kaggle IEEE-CIS dataset** (`~650 MB` raw CSVs) on a 16 GB Windows 11 laptop (`< 1,024 MiB` peak RSS, zero Pandas), follow these exact steps in PowerShell:

### Step 1 — Obtain the Raw IEEE-CIS CSV Files
1. Sign in to Kaggle and accept the competition rules on the [IEEE-CIS Fraud Detection page](https://www.kaggle.com/competitions/ieee-fraud-detection/data).
2. Download `train_transaction.csv` and `train_identity.csv` (or the full competition `.zip`) and place both CSVs inside `data/raw/`:
   - `data/raw/train_transaction.csv` (`590,540` rows, 394 columns)
   - `data/raw/train_identity.csv` (`144,233` rows, 41 columns — optional but recommended for device/identity signals)

*(Optional via Kaggle CLI if you have `~/.kaggle/kaggle.json` configured):*

```powershell
uv tool run kaggle competitions download -c ieee-fraud-detection -p data/raw
```

```powershell
Expand-Archive -Path data/raw/ieee-fraud-detection.zip -DestinationPath data/raw -Force
```

### Step 2 — Run the Complete 4-Stage Pipeline on IEEE-CIS CSVs
Execute the unified orchestrator in `--mode ieee`:

```powershell
uv run python -m src.pipeline --mode ieee --transaction-csv data/raw/train_transaction.csv --identity-csv data/raw/train_identity.csv --replay-limit 500
```

What happens under the hood without exceeding `1,024 MiB` RAM:
1. **Streaming Downcast Ingestion (`src/data/ingest.py`):** `Polars` scans both CSVs lazily (`pl.scan_csv`), deduplicates `train_identity.csv` on `TransactionID`, left-joins identity attributes, downcasts every `Float64 -> Float32` and `Int64 -> Int32`, sorts strictly by `(TransactionDT, TransactionID)`, and sinks Zstd-compressed `.parquet` to `data/processed/ieee_transactions.parquet`.
2. **Non-Shuffled 60/15/10/15 Split (`src/data/splitter.py`):** Slices `train` (60%), `calibration` (15%), `policy` (10%), and `test` (15%) chronologically and runs an out-of-core `DuckDB` SQL boundary audit confirming `max(DT_k) <= min(DT_{k+1})` and exact row conservation.
3. **Narrow-Projection Causal Features (`src/features/pipeline.py`):** Projects only the 9 causal entity/amount columns (`TransactionID`, `TransactionDT`, `TransactionAmt`, `card1`, `card2`, `addr1`, `dist1`, `DeviceInfo`, `P_emaildomain`), computes all 58 past-only behavioral features across splits, and column-joins them back onto each split's raw Vesta/device columns one split at a time (`del ...; gc.collect()`).
4. **Training, Calibration, Conformal Triage, Serving Replay & Drift (`Stage B -> Stage D`):** Fits Champion v1 & Challenger v2 `LightGBM` (`n_jobs = 6`), fits post-hoc calibrators on `calibration`, tunes the `<= 2.0%` daily review capacity hurdle on `policy`, evaluates the 4-system dollar ablation on `test`, replays 500 OOT transactions into `artifacts/shadow_predictions.sqlite3`, and writes drift/KPI reports.

### Step 3 — Run Slice Error Analysis & Refresh Benchmark Charts

```powershell
uv run python -m src.evaluation.error_analysis
```

```powershell
uv run python -m src.evaluation.visuals
```

### Step 4 — Launch the API & Interactive Operations Console

```powershell
uv run uvicorn src.serving.app:app --host 127.0.0.1 --port 8000
```

In a second PowerShell terminal:

```powershell
uv run streamlit run app/dashboard.py
```

---

## 2. Mathematical & Systems Architecture

### 2.1 Causal Point-in-Time Feature Engineering (`src/features/`)
Every engineered behavioral feature satisfies **strict prefix invariance**: for any chronological transaction sequence $x_1, \dots, x_T$ ordered by `(TransactionDT, TransactionID)` and any prefix $t \le T$,

$$f(x_1, \dots, x_t)_t = f(x_1, \dots, x_T)_t$$

- **Same-Second Tie Isolation:** Transactions sharing an identical `TransactionDT` second are disambiguated by constructing a strictly increasing microsecond synthetic timeline $\tau_i = \text{TransactionDT}_i \cdot 10^6 + \text{rank}_i$ and evaluating `Polars` rolling windows (`10m`, `1h`, `24h`, `7d`) with `closed="left"` so row $i$ never observes itself or same-second future rows.
- **Null-Entity Isolation:** Missing `card2`, `addr1`, `DeviceInfo`, or `P_emaildomain` values are mapped to `TransactionID`-scoped sentinels (`__null_device_<tx_id>`) prior to grouping so unrelated anonymous guests never pool velocity or spend histories.
- **Train-Anchored Bayesian Spend Shrinkage:** Prior card and account spend means are regularized purely with `train`-split global statistics $(\mu_{\text{train}}, m = 5.0)$:

$$\hat{\mu}_{e, t} = \frac{\sum_{j < t, e_j = e} A_j + m \cdot \mu_{\text{train}}}{N_{e, <t} + m}$$

These invariants are verified in `src/features/audit.py` and `tests/test_feature_leakage.py` via prefix-truncation, adversarial future-amount/entity corruption, and target-flip tests.

### 2.2 Probability Calibration (`src/models/calibration.py`)
Asymmetric dollar routing requires well-calibrated probabilities $\hat{p} \approx \mathbb{P}(Y = 1 \mid X)$, not merely rank-ordered scores. Raw regularized `LightGBM` scores exhibit probability inflation under temporal class imbalance (`ECE = 0.06061` on OOT `test`). We fit three post-hoc calibrators strictly on the held-out `Calibration (15%)` split:
1. **Isotonic Regression (PAVA):** Non-parametric monotonic step function (`ECE = 0.00892`).
2. **Log-Odds Platt Scaling:** Sigmoid regression fitted on clamped log-odds $\log(\hat{p}_{\text{raw}} / (1 - \hat{p}_{\text{raw}}))$ rather than raw `[0, 1]` probabilities (`ECE = 0.00560`, preserving exact monotonic ranking `PR-AUC = 0.4565`).
3. **Inductive Venn-ABERS:** Multi-probability isotonic calibration returning regularized midpoint probabilities with finite-sample calibration guarantees (`ECE = 0.00581`).

### 2.3 Split-Conformal Uncertainty & Asymmetric Dollar Triage (`src/decision/`)
Given calibrated fraud probability $\hat{p}_i$ and transaction principal $A_i$, the expected financial loss of each operational action configured in `configs/policy.yaml` is:

$$\mathbb{E}[\text{Loss}(\text{Approve}) \mid \hat{p}_i, A_i] = \hat{p}_i \cdot (A_i + F_{\text{cb}})$$

$$\mathbb{E}[\text{Loss}(\text{Block}) \mid \hat{p}_i, A_i] = (1 - \hat{p}_i) \cdot (m_{\text{margin}} \cdot A_i)$$

$$\mathbb{E}[\text{Loss}(\text{Triage}) \mid \hat{p}_i, A_i] = c_{\text{review}} + \hat{p}_i \cdot (r_{\text{resid}} \cdot A_i)$$

where $F_{\text{cb}} = \$15.00$ (chargeback fee), $m_{\text{margin}} = 0.10$ (merchant net margin), $c_{\text{review}} = \$2.50$ (step-up / analyst review cost), and $r_{\text{resid}} = 0.15$ (residual slip-through rate on triaged fraud).

- **Amount-Dependent Automated Break-Even:** Without triage, `AUTO_BLOCK` beats `AUTO_APPROVE` whenever $\hat{p}_i > p^*(A_i) = \frac{m_{\text{margin}} A_i}{(1 + m_{\text{margin}}) A_i + F_{\text{cb}}}$. Unlike a static `0.50` cutoff, $p^*(A_i)$ ranges from `~3.8%` on `$10` probes (where the `$15` chargeback fee dominates) up to `~8.9%` on `$1,000` purchases.
- **Conformal Routing & Capacity Prioritization:** Split-conformal prediction (`Mondrian` class-conditional or `MAPIE` LAC at $1 - \alpha = 95\%$) partitions traffic into `{Legit}`, `{Fraud}`, and ambiguous `{Legit, Fraud}` sets. Ambiguous transactions with positive expected triage savings

$$\Delta_i = \min\big(\mathbb{E}[\text{Loss}(\text{Approve})], \mathbb{E}[\text{Loss}(\text{Block})]\big) - \mathbb{E}[\text{Loss}(\text{Triage})] > 0$$

are ranked by $\Delta_i$ up to the daily analyst capacity cap (`max_daily_review_rate = 2.0%`); overflow transactions fall back seamlessly to the minimum expected-loss automated decision. For stateless single-request serving (`POST /score`), the router tunes an online dollar-benefit hurdle $\tau_{\text{hurdle}}$ (`$4.58`) on the `Policy (10%)` split matching the `2.0%` capacity rate.

### 2.4 Low-Latency Serving, Selective `TreeSHAP` & Shadow Router (`src/serving/`)
- **Zero-DataFrame Single-Row Fast Path:** `TabularFeatureEncoder.transform_single_dict` encodes incoming JSON dictionaries directly into a pre-allocated `(1, F)` `Float32` NumPy buffer (`p50 = 2.76 ms`, `p95 = 8.36 ms`).
- **Selective `TreeSHAP`:** `shap.TreeExplainer` runs exclusively when Champion routes a transaction to `TRIAGE` or `AUTO_BLOCK` (`~10.6%` of replayed traffic), never wasting CPU cycles on routine `AUTO_APPROVE` payments (`0` reason codes emitted by contract).
- **Fault-Isolated Shadow Challenger v2:** Every scored request logs Champion v1 alongside Challenger v2 asynchronously (`FastAPI BackgroundTasks`) into an embedded `SQLite (WAL)` database (`artifacts/shadow_predictions.sqlite3`). Challenger exceptions are trapped and counted without failing or slowing Champion responses.

---

## 3. Containerized Deployment Runbook (`Docker` & `Docker Compose`)

Native `uv run` requires zero containers or background services. When deploying or demonstrating via Docker:

1. **(First run only) Materialize artifacts inside the `6`-CPU, `1,024 MiB`-capped init container:**

```powershell
docker compose --profile init run --rm pipeline-init
```

2. **Start the `fraud-api` (`:8000`) and `fraud-console` (`:8501`) services:**

```powershell
docker compose up --build -d fraud-api fraud-console
```

3. **Score a live transaction via PowerShell `Invoke-RestMethod`:**

```powershell
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/score" -ContentType "application/json" -Body '{"TransactionID": 9900001, "TransactionDT": 7860100, "TransactionAmt": 425.00, "ProductCD": "C", "card1": 4512, "card4": "visa", "card6": "credit", "DeviceType": "mobile", "P_emaildomain": "gmail.com", "C1": 6.0, "behavioral_context": {"card_tx_count_10m": 4, "card_amt_sum_10m": 1290.0, "card_time_since_prev_tx_sec": 45.0, "card_is_new_device": 1}}'
```

4. **Open the interfaces:**
   - FastAPI OpenAPI Docs: http://127.0.0.1:8000/docs
   - Rolling Telemetry & Shadow Stats: http://127.0.0.1:8000/metrics
   - Streamlit Risk Operations Console: http://127.0.0.1:8501
