"""
Workload - Option 3: Monte-Carlo estimation of pi with n samples.

Draw n random points (x, y) uniformly in the unit square and count the
points inside the quarter circle x^2 + y^2 <= 1. Then pi ~= 4 * hits / n.

* serial_pi(n)          -> the fastest single-threaded version (T_S).
                           It is NumPy-vectorised and works in fixed-size
                           chunks, so memory stays bounded and the arrays
                           fit in cache, with no per-sample Python overhead.
* parallel_pi(n, pool)  -> splits n samples across the p worker processes
                           of a multiprocessing.Pool. Each worker runs the
                           same chunked kernel on an independent random
                           stream (SeedSequence.spawn). The partial hit
                           counts are summed (a reduction) in the parent.

Author: Muhammad Muneeb Ahmad (23F-0663)
"""
from __future__ import annotations

import numpy as np

# 2^20 samples per chunk: two float32 arrays of 4 MB each.
# Big enough to amortise NumPy call overhead, small enough to stay cache-friendly.
CHUNK = 1 << 20


def _count_hits(n_samples: int, seed) -> int:
    """Count the samples inside the quarter circle (the compute kernel).

    float32 random numbers are about 2x faster to generate than float64 and
    are accurate enough for this estimate.
    """
    rng = np.random.default_rng(seed)
    hits = 0
    remaining = n_samples
    while remaining > 0:
        m = CHUNK if remaining > CHUNK else remaining
        x = rng.random(m, dtype=np.float32)
        y = rng.random(m, dtype=np.float32)
        # x*x + y*y <= 1, done in place to avoid temporary arrays
        np.multiply(x, x, out=x)
        np.multiply(y, y, out=y)
        np.add(x, y, out=x)
        hits += int(np.count_nonzero(x <= 1.0))
        remaining -= m
    return hits


def serial_pi(n: int, seed: int = 12345) -> float:
    """Serial (single-threaded) Monte-Carlo estimate of pi."""
    return 4.0 * _count_hits(n, seed) / n


def _worker(args) -> int:
    """Pool task: count hits for one share of the samples."""
    n_share, seed_seq = args
    return _count_hits(n_share, seed_seq)


def split_work(n: int, p: int) -> list[int]:
    """Split n samples into p near-equal shares (they differ by at most 1)."""
    base, extra = divmod(n, p)
    return [base + (1 if i < extra else 0) for i in range(p)]


def parallel_pi(n: int, pool, p: int, seed: int = 12345) -> float:
    """Parallel Monte-Carlo estimate of pi on a running Pool of p processes.

    Steps: decompose (split_work), map to workers (pool.map), then reduce
    (sum). Every worker gets a statistically independent child seed, so the
    random streams never overlap.
    """
    shares = split_work(n, p)
    child_seeds = np.random.SeedSequence(seed).spawn(p)
    hits = pool.map(_worker, list(zip(shares, child_seeds)), chunksize=1)
    return 4.0 * sum(hits) / n
