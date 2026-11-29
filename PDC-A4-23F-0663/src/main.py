"""
PDC Assignment - Question 3: Parallel Performance Analyzer (end-to-end driver)

    python src/main.py

1. Part A - time the serial and the parallel Monte-Carlo pi for
   n in {1e6, 1e7, 1e8} and p in {1, 2, 4, 8}, 5 repetitions each,
   and write every measurement to results/raw_timings.csv.
2. Part B - compute the metrics (metrics.py) -> results/metrics.csv and a terminal table.
3. Part C - draw all the plots (plot.py) -> figures/.

Optional flags (for quick testing only):
    --sizes 1000000 10000000   --procs 1 2 4   --reps 3   --skip-run

Author: Muhammad Muneeb Ahmad (23F-0663)
"""
from __future__ import annotations

import argparse
import csv
import multiprocessing as mp
import os
import statistics
import sys
import time
from pathlib import Path

# Make the sibling modules importable whatever the current working directory is.
SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
sys.path.insert(0, str(SRC))

import workload  # noqa: E402
import metrics   # noqa: E402
import plot      # noqa: E402

RESULTS = ROOT / "results"
RAW_CSV = RESULTS / "raw_timings.csv"

DEFAULT_SIZES = [10**6, 10**7, 10**8]
DEFAULT_PROCS = [1, 2, 4, 8]
DEFAULT_REPS = 5


def _warm(_):
    """Tiny task that makes every worker import NumPy before timing starts."""
    return workload._count_hits(1000, 0)


def run_experiments(sizes, procs, reps) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    rows = []

    print(f"Workload: Monte-Carlo pi | sizes={sizes} | p={procs} | reps={reps}")
    print(f"Logical CPUs reported by OS: {os.cpu_count()}\n")

    # ---------------- serial baseline T_S ----------------
    # Untimed warm-up: the first NumPy RNG call pays one-time costs
    # (lazy initialisation, page faults) that do not belong in T_S.
    workload.serial_pi(2 * workload.CHUNK, seed=0)
    for n in sizes:
        times = []
        for r in range(1, reps + 1):
            t0 = time.perf_counter()
            pi = workload.serial_pi(n, seed=1000 + r)
            dt = time.perf_counter() - t0
            times.append(dt)
            rows.append(["pi_serial", n, 1, r, f"{dt:.6f}"])
        print(f"[serial]   n={n:>11,}  median={statistics.median(times):.4f}s  pi~{pi:.6f}")

    # ---------------- parallel T_P ----------------
    # One Pool per p, created and warmed up BEFORE timing. Process start-up
    # (expensive with Windows 'spawn') is a one-time cost and is not part of
    # T_P. What is timed: work decomposition, task dispatch (pickling), the
    # parallel compute, result collection and the final reduction.
    for p in procs:
        with mp.Pool(processes=p) as pool:
            pool.map(_warm, range(p), chunksize=1)
            for n in sizes:
                times = []
                for r in range(1, reps + 1):
                    t0 = time.perf_counter()
                    pi = workload.parallel_pi(n, pool, p, seed=1000 + r)
                    dt = time.perf_counter() - t0
                    times.append(dt)
                    rows.append(["pi_parallel", n, p, r, f"{dt:.6f}"])
                print(f"[parallel] n={n:>11,}  p={p}  median={statistics.median(times):.4f}s  pi~{pi:.6f}")

    with RAW_CSV.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["workload", "n", "p", "run", "time_sec"])
        w.writerows(rows)
    print(f"\nSaved {len(rows)} measurements -> {RAW_CSV.relative_to(ROOT)}\n")


def main() -> None:
    ap = argparse.ArgumentParser(description="PDC Parallel Performance Analyzer")
    ap.add_argument("--sizes", type=int, nargs="+", default=DEFAULT_SIZES)
    ap.add_argument("--procs", type=int, nargs="+", default=DEFAULT_PROCS)
    ap.add_argument("--reps", type=int, default=DEFAULT_REPS)
    ap.add_argument("--skip-run", action="store_true",
                    help="reuse the existing raw_timings.csv; only recompute metrics and plots")
    args = ap.parse_args()

    t0 = time.perf_counter()
    if not args.skip_run:
        run_experiments(args.sizes, args.procs, args.reps)
    metrics.main()
    plot.main()
    print(f"\nDone in {time.perf_counter() - t0:.1f}s.")


if __name__ == "__main__":
    mp.freeze_support()   # needed for multiprocessing on Windows
    main()
