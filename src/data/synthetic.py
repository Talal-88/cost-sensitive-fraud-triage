"""Deterministic synthetic payment stream generator with injected late-window concept drift."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from src.config import load_policy
from src.data.schemas import DatasetSummary, summarize_parquet_dataset
from src.runtime import check_ram_budget, configure_thread_caps, release_memory

_CARD_NETWORKS = np.array(["visa", "mastercard", "discover", "american express"], dtype=object)
_CARD_TYPES = np.array(["debit", "credit"], dtype=object)
_PRODUCT_CODES = np.array(["W", "C", "R", "H", "S"], dtype=object)
_DRIFT_PRODUCT_CODES = np.array(["C", "S", "W"], dtype=object)
_EMAIL_DOMAINS = np.array(
    ["gmail.com", "yahoo.com", "outlook.com", "icloud.com", "hotmail.com", "company.io"],
    dtype=object,
)
_RISKY_EMAIL_DOMAINS = np.array(
    ["protonmail.com", "anonymous.org", "maildrop.cc", "gmail.com"],
    dtype=object,
)
_DESKTOP_DEVICES = np.array(["Windows 11", "Windows 10", "MacOS", "Linux x86_64"], dtype=object)
_MOBILE_DEVICES = np.array(["iOS Device", "Android 14", "Android 13", "Pixel Mobile"], dtype=object)
_M4_TIERS = np.array(["M0", "M1", "M2"], dtype=object)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    clipped = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def generate_synthetic_stream(
    output_parquet: str | Path,
    *,
    n_rows: int = 100_000,
    seed: int = 42,
    span_days: int = 90,
    drift_start_fraction: float = 0.85,
    max_ram_mb: int = 1024,
    n_jobs: int = 6,
) -> DatasetSummary:
    """Generate a chronological payment transaction stream with realistic fraud & drift.

    Simulates recurring cardholders, sequential velocity/card-testing bursts, account
    takeover (ATO) device/email switches, and a late-window concept drift regime in the
    final (1 - drift_start_fraction) segment where attacks shift toward stealth mid-ticket
    mobile digital transactions.
    """
    if n_rows < 500:
        msg = f"n_rows must be >= 500 for meaningful split and drift structure, got {n_rows}"
        raise ValueError(msg)
    if not (0.50 <= drift_start_fraction < 0.98):
        msg = f"drift_start_fraction must be in [0.50, 0.98), got {drift_start_fraction}"
        raise ValueError(msg)

    configure_thread_caps(n_jobs)
    out_path = Path(output_parquet)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    start_dt = 86_400
    horizon_sec = span_days * 86_400
    drift_cutoff_dt = int(start_dt + drift_start_fraction * horizon_sec)

    # Recurring card entities (~18 transactions per card on average).
    n_cards = max(120, n_rows // 18)
    card_ids = np.arange(10_000, 10_000 + n_cards, dtype=np.int32)
    card_issuer = rng.integers(100, 600, size=n_cards, dtype=np.int32).astype(np.float32)
    card_network_idx = rng.choice(len(_CARD_NETWORKS), size=n_cards, p=[0.52, 0.34, 0.08, 0.06])
    card_type_idx = rng.choice(len(_CARD_TYPES), size=n_cards, p=[0.67, 0.33])
    card_home_addr = rng.integers(100, 540, size=n_cards, dtype=np.int32).astype(np.float32)
    card_base_amt = np.exp(rng.normal(loc=3.95, scale=0.62, size=n_cards)).astype(np.float32)
    card_home_mobile = rng.random(size=n_cards) < 0.42
    card_home_email_idx = rng.integers(0, len(_EMAIL_DOMAINS), size=n_cards)
    card_first_seen_dt = start_dt - rng.integers(0, 180 * 86_400, size=n_cards, dtype=np.int32)

    # Split generation into regular organic arrivals (~93%) and sequential burst clusters (~7%).
    burst_sizes_target = max(10, int(n_rows * 0.07) // 4)
    burst_lengths = rng.integers(3, 6, size=burst_sizes_target)
    n_burst_rows = int(np.sum(burst_lengths))
    if n_burst_rows >= n_rows // 3:
        n_burst_rows = n_rows // 5
        burst_lengths = np.full(max(1, n_burst_rows // 4), 4, dtype=np.int64)
        n_burst_rows = int(np.sum(burst_lengths))
    n_regular_rows = n_rows - n_burst_rows

    # 1. Regular cardholder transactions with diurnal time modulation.
    reg_raw_u = np.sort(rng.random(size=n_regular_rows))
    diurnal_jitter = (np.sin(2.0 * np.pi * reg_raw_u * span_days - 1.2) * 3200.0).astype(np.int32)
    reg_dt = np.clip(
        start_dt + (reg_raw_u * horizon_sec).astype(np.int32) + diurnal_jitter,
        start_dt,
        start_dt + horizon_sec,
    )
    card_weights = rng.dirichlet(np.ones(n_cards, dtype=np.float64))
    reg_card_idx = rng.choice(n_cards, size=n_regular_rows, p=card_weights)
    reg_is_burst = np.zeros(n_regular_rows, dtype=bool)
    reg_burst_step = np.zeros(n_regular_rows, dtype=np.int32)

    # 2. Sequential burst transactions (compromised card probes + rapid legitimate checkouts).
    n_bursts = len(burst_lengths)
    burst_anchor_dt = rng.integers(start_dt + 3600, start_dt + horizon_sec - 1800, size=n_bursts)
    burst_card_idx_per_cluster = rng.integers(0, n_cards, size=n_bursts)

    burst_card_idx = np.repeat(burst_card_idx_per_cluster, burst_lengths)
    burst_base_dt = np.repeat(burst_anchor_dt, burst_lengths)
    burst_step = np.concatenate([np.arange(length, dtype=np.int32) for length in burst_lengths])
    step_gaps = rng.integers(25, 210, size=n_burst_rows, dtype=np.int32) * (burst_step + 1)
    burst_dt = np.clip(burst_base_dt + step_gaps, start_dt, start_dt + horizon_sec).astype(np.int32)
    burst_flag = np.ones(n_burst_rows, dtype=bool)

    # Merge and sort strictly chronologically.
    all_dt = np.concatenate([reg_dt, burst_dt])
    all_card_idx = np.concatenate([reg_card_idx, burst_card_idx])
    all_is_burst = np.concatenate([reg_is_burst, burst_flag])
    all_burst_step = np.concatenate([reg_burst_step, burst_step])

    chrono_order = np.argsort(all_dt, kind="mergesort")
    all_dt = all_dt[chrono_order]
    all_card_idx = all_card_idx[chrono_order]
    all_is_burst = all_is_burst[chrono_order]
    all_burst_step = all_burst_step[chrono_order]

    in_drift_window = all_dt >= drift_cutoff_dt
    tx_id = np.arange(1_000_001, 1_000_001 + n_rows, dtype=np.int32)

    # Device & channel behavior (covariate shift in drift window: sharp jump in mobile share).
    mobile_flag = card_home_mobile[all_card_idx].copy()
    new_device_event = all_is_burst | (rng.random(size=n_rows) < 0.085)
    mobile_override_prob = np.where(in_drift_window, 0.82, 0.48)
    override_mask = new_device_event | (in_drift_window & (rng.random(size=n_rows) < 0.38))
    mobile_flag = np.where(
        override_mask, rng.random(size=n_rows) < mobile_override_prob, mobile_flag
    )

    device_type = np.where(mobile_flag, "mobile", "desktop")
    desk_choices = _DESKTOP_DEVICES[rng.integers(0, len(_DESKTOP_DEVICES), size=n_rows)]
    mob_choices = _MOBILE_DEVICES[rng.integers(0, len(_MOBILE_DEVICES), size=n_rows)]
    device_info = np.where(mobile_flag, mob_choices, desk_choices)

    # Email domain & product line (risky email switches on ATO/bursts, digital shift in drift).
    home_emails = _EMAIL_DOMAINS[card_home_email_idx[all_card_idx]]
    risky_email_switch = (all_is_burst & (rng.random(size=n_rows) < 0.62)) | (
        rng.random(size=n_rows) < np.where(in_drift_window, 0.09, 0.04)
    )
    risky_emails = _RISKY_EMAIL_DOMAINS[rng.integers(0, len(_RISKY_EMAIL_DOMAINS), size=n_rows)]
    email_domain = np.where(risky_email_switch, risky_emails, home_emails)

    base_prod = _PRODUCT_CODES[
        rng.choice(len(_PRODUCT_CODES), size=n_rows, p=[0.62, 0.14, 0.09, 0.08, 0.07])
    ]
    drift_prod = _DRIFT_PRODUCT_CODES[
        rng.choice(len(_DRIFT_PRODUCT_CODES), size=n_rows, p=[0.46, 0.34, 0.20])
    ]
    product_cd = np.where(in_drift_window & (all_is_burst | mobile_flag), drift_prod, base_prod)

    # Transaction amounts: organic log-normal vs pre-drift high-ticket vs drift stealth bursts.
    base_scale = card_base_amt[all_card_idx]
    organic_mult = np.exp(rng.normal(loc=0.0, scale=0.48, size=n_rows)).astype(np.float32)
    tx_amt = (base_scale * organic_mult).astype(np.float32)

    pre_drift_burst = all_is_burst & (~in_drift_window)
    # Escalate probe (step 0 small) -> cash-out (steps >= 1 large).
    probe_mask = pre_drift_burst & (all_burst_step == 0)
    cashout_mask = pre_drift_burst & (all_burst_step > 0)
    tx_amt = np.where(
        probe_mask,
        rng.uniform(2.50, 18.0, size=n_rows).astype(np.float32),
        tx_amt,
    )
    tx_amt = np.where(
        cashout_mask,
        (base_scale * rng.uniform(2.8, 6.8, size=n_rows)).astype(np.float32),
        tx_amt,
    )

    # Late-window concept drift: attackers cap amounts to $95-$235 stealth range vs static rules.
    drift_burst = all_is_burst & in_drift_window
    tx_amt = np.where(
        drift_burst,
        rng.uniform(95.0, 235.0, size=n_rows).astype(np.float32),
        tx_amt,
    )
    # Isolated non-burst ATO attempts.
    ato_isolated = (~all_is_burst) & new_device_event & risky_email_switch
    tx_amt = np.where(
        ato_isolated & (~in_drift_window),
        (base_scale * rng.uniform(2.4, 5.5, size=n_rows)).astype(np.float32),
        tx_amt,
    )
    tx_amt = np.where(
        ato_isolated & in_drift_window,
        rng.uniform(110.0, 245.0, size=n_rows).astype(np.float32),
        tx_amt,
    )
    tx_amt = np.round(np.clip(tx_amt, 1.25, 4800.0), 2).astype(np.float32)

    # Distance & auxiliary count/age signals.
    dist_scale = np.where(in_drift_window, 85.0, 32.0)
    dist1 = rng.exponential(scale=dist_scale, size=n_rows).astype(np.float32)
    dist1 = np.where(new_device_event, dist1 * np.float32(2.6), dist1).astype(np.float32)

    # Compute exact point-in-time per-card time-since-previous-tx for realistic fraud DGP.
    card_order = np.argsort(all_card_idx, kind="mergesort")
    sorted_cards = all_card_idx[card_order]
    sorted_dts = all_dt[card_order]
    prev_gap_sorted = np.full(n_rows, 86_400.0 * 7.0, dtype=np.float32)
    same_card = sorted_cards[1:] == sorted_cards[:-1]
    prev_gap_sorted[1:] = np.where(
        same_card,
        np.maximum(1.0, (sorted_dts[1:] - sorted_dts[:-1]).astype(np.float32)),
        86_400.0 * 7.0,
    )
    prev_gap = np.empty(n_rows, dtype=np.float32)
    prev_gap[card_order] = prev_gap_sorted

    spend_ratio = tx_amt / np.maximum(base_scale, 5.0)
    hour_of_day = ((all_dt % 86_400) / 3600.0).astype(np.float32)
    late_night = ((hour_of_day >= 1.0) & (hour_of_day <= 5.5)).astype(np.float32)
    rapid_tx = (prev_gap < 600.0).astype(np.float32)
    digital_prod = np.isin(product_cd, ["C", "S"]).astype(np.float32)

    c1_signal = (
        1.0 + rapid_tx * rng.integers(2, 7, size=n_rows) + new_device_event.astype(np.float32)
    ).astype(np.float32)
    c2_signal = (
        1.0 + risky_email_switch.astype(np.float32) * rng.integers(1, 5, size=n_rows)
    ).astype(np.float32)
    d1_days = np.maximum(0.0, (all_dt - card_first_seen_dt[all_card_idx]) / 86_400.0).astype(
        np.float32
    )
    m4_tier = _M4_TIERS[
        np.clip(
            risky_email_switch.astype(np.int32) + new_device_event.astype(np.int32),
            0,
            2,
        )
    ]

    # Calibrated latent log-odds with irreducible overlap + post-cutoff concept shift.
    pre_logits = (
        -4.85
        + 1.65 * rapid_tx
        + 0.42 * np.minimum(spend_ratio, 6.0)
        + 1.15 * risky_email_switch.astype(np.float32)
        + 0.85 * new_device_event.astype(np.float32)
        + 0.55 * late_night
        + 0.35 * digital_prod
        + 0.0022 * np.minimum(dist1, 400.0)
        + rng.normal(0.0, 0.45, size=n_rows).astype(np.float32)
    )
    # In drift regime: mid-ticket ($90-$250) + mobile + digital product + rapid velocity dominates.
    stealth_ticket = ((tx_amt >= 90.0) & (tx_amt <= 250.0)).astype(np.float32)
    drift_logits = (
        -4.45
        + 1.95 * rapid_tx
        + 1.35 * (stealth_ticket * mobile_flag.astype(np.float32) * digital_prod)
        + 1.20 * risky_email_switch.astype(np.float32)
        + 0.90 * new_device_event.astype(np.float32)
        + 0.0028 * np.minimum(dist1, 400.0)
        + rng.normal(0.0, 0.45, size=n_rows).astype(np.float32)
    )
    logits = np.where(in_drift_window, drift_logits, pre_logits)
    fraud_prob = _sigmoid(logits)
    is_fraud = rng.binomial(1, fraud_prob).astype(np.int32)

    # Inject realistic missingness into optional telemetry fields without touching primary keys.
    card2_col = card_issuer[all_card_idx].copy()
    card2_col[rng.random(size=n_rows) < 0.03] = np.nan
    dist1_col = dist1.copy()
    dist1_col[rng.random(size=n_rows) < 0.12] = np.nan

    addr1_col = (
        card_home_addr[all_card_idx]
        + np.where(new_device_event & (rng.random(size=n_rows) < 0.30), 45.0, 0.0)
    ).astype(np.float32)

    df = pl.DataFrame(
        {
            "TransactionID": pl.Series("TransactionID", tx_id, dtype=pl.Int32),
            "TransactionDT": pl.Series("TransactionDT", all_dt, dtype=pl.Int32),
            "TransactionAmt": pl.Series("TransactionAmt", tx_amt, dtype=pl.Float32),
            "isFraud": pl.Series("isFraud", is_fraud, dtype=pl.Int32),
            "ProductCD": pl.Series("ProductCD", product_cd.tolist(), dtype=pl.String),
            "card1": pl.Series("card1", card_ids[all_card_idx], dtype=pl.Int32),
            "card2": pl.Series("card2", card2_col, dtype=pl.Float32),
            "card4": pl.Series(
                "card4", _CARD_NETWORKS[card_network_idx[all_card_idx]].tolist(), dtype=pl.String
            ),
            "card6": pl.Series(
                "card6", _CARD_TYPES[card_type_idx[all_card_idx]].tolist(), dtype=pl.String
            ),
            "addr1": pl.Series("addr1", addr1_col, dtype=pl.Float32),
            "dist1": pl.Series("dist1", dist1_col, dtype=pl.Float32),
            "P_emaildomain": pl.Series("P_emaildomain", email_domain.tolist(), dtype=pl.String),
            "DeviceType": pl.Series("DeviceType", device_type.tolist(), dtype=pl.String),
            "DeviceInfo": pl.Series("DeviceInfo", device_info.tolist(), dtype=pl.String),
            "C1": pl.Series("C1", c1_signal, dtype=pl.Float32),
            "C2": pl.Series("C2", c2_signal, dtype=pl.Float32),
            "D1": pl.Series("D1", d1_days, dtype=pl.Float32),
            "M4": pl.Series("M4", m4_tier.tolist(), dtype=pl.String),
        }
    ).with_columns(
        pl.when(pl.col("card2").is_nan()).then(None).otherwise(pl.col("card2")).alias("card2"),
        pl.when(pl.col("dist1").is_nan()).then(None).otherwise(pl.col("dist1")).alias("dist1"),
    )

    df.write_parquet(out_path, compression="zstd")

    del df, tx_id, all_dt, tx_amt, is_fraud, logits, fraud_prob
    release_memory()
    rss_mb = check_ram_budget(max_ram_mb)

    return summarize_parquet_dataset(out_path, rss_mb=rss_mb, require_target=True)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate a chronological synthetic payment stream with late-window drift."
    )
    parser.add_argument("--n-rows", type=int, default=100_000, help="Number of transactions")
    parser.add_argument("--seed", type=int, default=None, help="Random seed override")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output Parquet path (defaults to <processed_dir>/synthetic_transactions.parquet)",
    )
    parser.add_argument("--policy", type=Path, default=None, help="Optional policy YAML path")
    return parser


def main() -> None:
    args = _build_arg_parser().parse_args()
    policy = load_policy(args.policy)
    paths = policy.paths.resolve_under()
    seed = policy.project.random_seed if args.seed is None else args.seed
    output = args.output or (paths.processed_dir / "synthetic_transactions.parquet")

    summary = generate_synthetic_stream(
        output,
        n_rows=args.n_rows,
        seed=seed,
        max_ram_mb=policy.hardware.max_ram_mb,
        n_jobs=policy.hardware.n_jobs,
    )
    fraud_pct = (summary.fraud_rate or 0.0) * 100.0
    print(
        f"Generated {summary.row_count:,} synthetic transactions -> {summary.path} "
        f"(fraud_rate={fraud_pct:.2f}%, {summary.file_size_mb:.2f} MiB, "
        f"RSS {summary.rss_mb:.1f} MiB)"
    )


if __name__ == "__main__":
    main()
