"""Runtime thread-cap and memory cleanup utilities."""

from __future__ import annotations

import gc
import os

import psutil

from src.config import MAX_ALLOWED_CPU_JOBS


def configure_thread_caps(n_jobs: int = MAX_ALLOWED_CPU_JOBS) -> int:
    """Pin thread-pool environment variables to prevent CPU saturation."""
    if n_jobs < 1 or n_jobs > MAX_ALLOWED_CPU_JOBS:
        msg = f"n_jobs must be between 1 and {MAX_ALLOWED_CPU_JOBS}, got {n_jobs}"
        raise ValueError(msg)

    thread_str = str(n_jobs)
    for env_var in (
        "POLARS_MAX_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_MAX_THREADS",
    ):
        os.environ[env_var] = thread_str
    return n_jobs


def release_memory() -> int:
    """Trigger explicit garbage collection between pipeline stages."""
    return gc.collect()


def get_process_rss_mb() -> float:
    """Return current resident set size (RSS) of this Python process in MiB."""
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024.0 * 1024.0)


def check_ram_budget(max_ram_mb: int = 1024) -> float:
    """Run garbage collection and verify current RSS stays within budget."""
    release_memory()
    rss_mb = get_process_rss_mb()
    if rss_mb > float(max_ram_mb):
        msg = f"Process RSS {rss_mb:.1f} MiB exceeded max_ram_mb budget ({max_ram_mb} MiB)"
        raise MemoryError(msg)
    return rss_mb
