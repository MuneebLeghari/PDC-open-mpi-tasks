"""
Part B - Metrics Engine.

Reads results/raw_timings.csv, takes the MEDIAN of the 5 runs for every
configuration, and computes these for each (n, p):

    Speedup              S   = T_S / T_P
    Efficiency           E   = S / p
    Cost                 C   = p * T_P
    Total overhead       T_o = p * T_P - T_S
    Serial fraction (Karp-Flatt / Amdahl)
                         f   = (1/S - 1/p) / (1 - 1/p)      (undefined for p = 1)

The results go to results/metrics.csv and are printed as a table.
Bonus: an isoefficiency estimate of the n needed to keep E >= 0.6 as p doubles.

Run on its own:  python src/metrics.py

Author: Muhammad Muneeb Ahmad (23F-0663)
"""
from __future__ import annotations

import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = ROOT / "results" / "raw_timings.csv"
METRICS_CSV = ROOT / "results" / "metrics.csv"

TARGET_E = 0.6


# ----------------------------------------------------------------------
# The five metric functions
# ----------------------------------------------------------------------
def speedup(t_s: float, t_p: float) -> float:
    """S = T_S / T_P"""
    return t_s / t_p


def efficiency(s: float, p: int) -> float:
    """E = S / p"""
    return s / p


def cost(p: int, t_p: float) -> float:
    """C = p * T_P (processor-time product)"""
    return p * t_p


def total_overhead(p: int, t_p: float, t_s: float) -> float:
    """T_o = p * T_P - T_S (work done in parallel beyond the serial work)"""
    return p * t_p - t_s


def serial_fraction(s: float, p: int) -> float:
    """Experimentally determined serial fraction (Karp-Flatt metric):
       f = (1/S - 1/p) / (1 - 1/p). Undefined (NaN) for p = 1."""
    if p == 1:
        return float("nan")
    return (1.0 / s - 1.0 / p) / (1.0 - 1.0 / p)


# ----------------------------------------------------------------------
def load_medians(path: Path = RAW_CSV):
    """Return (T_S[n], T_P[(n, p)]) from the median of the runs."""
    serial = defaultdict(list)
    parallel = defaultdict(list)
    with path.open(newline="") as fh:
        for row in csv.DictReader(fh):
            n, p, t = int(row["n"]), int(row["p"]), float(row["time_sec"])
            if row["workload"].endswith("serial"):
                serial[n].append(t)
            else:
                parallel[(n, p)].append(t)
    t_s = {n: statistics.median(v) for n, v in serial.items()}
    t_p = {k: statistics.median(v) for k, v in parallel.items()}
    return t_s, t_p


def compute(t_s: dict, t_p: dict) -> list[dict]:
    rows = []
    for (n, p) in sorted(t_p):
        ts, tp = t_s[n], t_p[(n, p)]
        s = speedup(ts, tp)
        rows.append({
            "n": n, "p": p,
            "T_S_sec": ts, "T_P_sec": tp,
            "speedup": s,
            "efficiency": efficiency(s, p),
            "cost_sec": cost(p, tp),
            "overhead_sec": total_overhead(p, tp, ts),
            "serial_fraction": serial_fraction(s, p),
        })
    return rows


def write_csv(rows: list[dict], path: Path = METRICS_CSV) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6f}" if isinstance(v, float) and not math.isnan(v)
                            else ("" if isinstance(v, float) else v))
                        for k, v in r.items()})


def format_table(rows: list[dict]) -> str:
    hdr = ["n", "p", "T_S (s)", "T_P (s)", "Speedup", "Effic.", "Cost (s)", "T_o (s)", "Serial f"]
    lines = []
    body = []
    for r in rows:
        f = r["serial_fraction"]
        body.append([
            f"{r['n']:.0e}".replace("e+0", "e"), str(r["p"]),
            f"{r['T_S_sec']:.4f}", f"{r['T_P_sec']:.4f}",
            f"{r['speedup']:.3f}", f"{r['efficiency']:.3f}",
            f"{r['cost_sec']:.4f}", f"{r['overhead_sec']:+.4f}",
            "   -" if math.isnan(f) else f"{f:.4f}",
        ])
    widths = [max(len(h), *(len(b[i]) for b in body)) for i, h in enumerate(hdr)]
    sep = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
    lines.append(sep)
    lines.append("| " + " | ".join(h.rjust(w) for h, w in zip(hdr, widths)) + " |")
    lines.append(sep.replace("-", "="))
    prev_n = None
    for r, b in zip(rows, body):
        if prev_n is not None and r["n"] != prev_n:
            lines.append(sep)
        lines.append("| " + " | ".join(c.rjust(w) for c, w in zip(b, widths)) + " |")
        prev_n = r["n"]
    lines.append(sep)
    return "\n".join(lines)


# ----------------------------------------------------------------------
# Bonus: isoefficiency estimate
# ----------------------------------------------------------------------
def _linfit(xs, ys):
    """Least-squares fit y = a + b*x; returns (a, b)."""
    k = len(xs)
    mx, my = sum(xs) / k, sum(ys) / k
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        return my, 0.0
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    return my - b * mx, b


def isoefficiency(t_s: dict, t_p: dict, target: float = TARGET_E) -> str:
    """Estimate the smallest n that keeps E >= target for each p > 1.

    Model:  W(n) = T_S(n) ~= w * n         (useful work, linear in n)
            T_o(n, p) ~= c0(p) + c1(p) * n (fixed + size-proportional overhead)
    From E = 1 / (1 + T_o / W):
            E >= target  <=>  W >= K * T_o,   K = target / (1 - target) = 1.5
            <=>  n >= K*c0 / (w - K*c1)       (only if w > K*c1)
    If w <= K*c1, the size-proportional overhead alone is too large and no n
    reaches the target at that p.
    """
    K = target / (1.0 - target)
    ns = sorted(t_s)
    _, w = _linfit(ns, [t_s[n] for n in ns])          # seconds per sample
    procs = sorted({p for (_, p) in t_p if p > 1})
    out = [f"Bonus - isoefficiency estimate (keep E >= {target}):",
           f"  model: T_S(n) = {w:.3e}*n s;  T_o(n,p) = c0(p) + c1(p)*n;  need T_S >= {K:.1f}*T_o"]
    prev = None
    for p in procs:
        pts = [n for n in ns if (n, p) in t_p]
        to = [p * t_p[(n, p)] - t_s[n] for n in pts]
        c0, c1 = _linfit(pts, to)
        c0 = max(c0, 0.0)
        if w - K * c1 <= 0:
            msg = "not reachable for any n (size-proportional overhead too large)"
            n_min = None
        else:
            n_min = K * c0 / (w - K * c1)
            n_min = max(n_min, 1.0)
            msg = f"n >= {n_min:,.0f}  (~{n_min:.2e})"
        growth = ""
        if prev and n_min:
            growth = f"   [x{n_min / prev:.1f} vs p={p // 2}]"
        out.append(f"  p = {p}: c0 = {c0:.4f}s, c1 = {c1:.3e}s/sample -> {msg}{growth}")
        prev = n_min
    out.append("  Interpretation: as p doubles, the fixed overhead c0 (dispatch, IPC, sync) grows,")
    out.append("  so n must grow at least in proportion to it (isoefficiency). Where c1 is large")
    out.append("  (p above the physical core count) adding work alone cannot restore E >= 0.6.")
    return "\n".join(out)


def main() -> list[dict]:
    t_s, t_p = load_medians()
    rows = compute(t_s, t_p)
    write_csv(rows)
    print("PERFORMANCE METRICS (median of runs per configuration)")
    print(format_table(rows))
    print(f"Saved -> {METRICS_CSV.relative_to(ROOT)}\n")
    print(isoefficiency(t_s, t_p))
    return rows


if __name__ == "__main__":
    main()
