"""
Part C - Automated Visualization.

Reads results/metrics.csv and writes these to figures/:
    1_time_vs_p.png        execution time vs p, one line per n
    2_speedup_vs_p.png     speedup vs p, with the ideal linear speedup (dashed)
    3_efficiency_vs_p.png  efficiency vs p, one line per n
    4_overhead_vs_p.png    total overhead T_o vs p
    5_dashboard.png        all four plots in one figure

Run on its own:  python src/plot.py

Author: Muhammad Muneeb Ahmad (23F-0663)
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # headless backend: write files only
import matplotlib.pyplot as plt            # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
METRICS_CSV = ROOT / "results" / "metrics.csv"
FIG_DIR = ROOT / "figures"

# Categorical colours in a fixed order (checked for colour-blind separation),
# plus a different marker per series so colour is never the only cue.
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
MARKERS = ["o", "s", "^", "D"]
INK = "#333333"
MUTED = "#8a8a8a"

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8,
    "axes.titleweight": "bold", "axes.titlesize": 12,
    "legend.frameon": False, "font.size": 10,
})


def load():
    data = defaultdict(lambda: defaultdict(list))   # data[n][metric] -> list over p
    with METRICS_CSV.open(newline="") as fh:
        for r in csv.DictReader(fh):
            n = int(r["n"])
            d = data[n]
            d["p"].append(int(r["p"]))
            d["T_P_sec"].append(float(r["T_P_sec"]))
            d["speedup"].append(float(r["speedup"]))
            d["efficiency"].append(float(r["efficiency"]))
            d["overhead_sec"].append(float(r["overhead_sec"]))
            d["T_S"] = float(r["T_S_sec"])
    return dict(sorted(data.items()))


def _label(n: int) -> str:
    return f"n = 10^{len(str(n)) - 1}"


def _series(ax, data, key):
    for i, (n, d) in enumerate(data.items()):
        ax.plot(d["p"], d[key], color=COLORS[i], marker=MARKERS[i], markersize=7,
                linewidth=2, markeredgecolor="white", markeredgewidth=1.5, label=_label(n))
    ps = sorted({p for d in data.values() for p in d["p"]})
    ax.set_xscale("log", base=2)
    ax.set_xticks(ps)
    ax.set_xticklabels([str(p) for p in ps])
    ax.set_xlim(ps[0] / 1.2, ps[-1] * 1.6)
    ax.set_xlabel("Number of processes p (workers)")


def _end_labels(ax, data, key, min_gap_px=13):
    """Direct-label each line at its right end. Labels that would overlap are
    pushed apart vertically (in screen pixels). Call this after the limits are set."""
    ax.figure.canvas.draw()
    pts = []
    for n, d in data.items():
        x, y = d["p"][-1], d[key][-1]
        pts.append([ax.transData.transform((x, y))[1], x, y, _label(n)])
    pts.sort()
    for k in range(1, len(pts)):
        if pts[k][0] - pts[k - 1][0] < min_gap_px:
            pts[k][0] = pts[k - 1][0] + min_gap_px
    for ypix, x, y, text in pts:
        y0 = ax.transData.transform((x, y))[1]
        ax.annotate(text, (x, y), xytext=(7, ypix - y0), textcoords="offset points",
                    va="center", fontsize=8, color=INK)


def plot_time(ax, data):
    _series(ax, data, "T_P_sec")
    ax.set_yscale("log")
    ax.set_ylabel("Parallel execution time T_P (seconds, log scale)")
    ax.set_title("Execution time vs. p")
    ax.legend(loc="center", bbox_to_anchor=(0.5, 0.66), ncol=3, title="Problem size")
    _end_labels(ax, data, "T_P_sec")


def plot_speedup(ax, data):
    _series(ax, data, "speedup")
    ps = sorted({p for d in data.values() for p in d["p"]})
    ax.plot(ps, ps, linestyle="--", color=MUTED, linewidth=1.5, label="Ideal (S = p)")
    ax.set_ylabel("Speedup S = T_S / T_P (unitless)")
    ax.set_title("Speedup vs. p")
    ax.set_ylim(0, max(ps) * 1.05)
    ax.legend(loc="upper left", title="Problem size")
    _end_labels(ax, data, "speedup")


def plot_eff(ax, data):
    _series(ax, data, "efficiency")
    ax.axhline(1.0, linestyle="--", color=MUTED, linewidth=1.2, label="Ideal (E = 1)")
    ax.axhline(0.6, linestyle=":", color=MUTED, linewidth=1.2, label="E = 0.6 target")
    ax.set_ylabel("Efficiency E = S / p (fraction)")
    ax.set_title("Efficiency vs. p")
    ax.set_ylim(0, 1.15)
    ax.legend(loc="lower left", title="Problem size")
    _end_labels(ax, data, "efficiency")


def plot_overhead(ax, data):
    _series(ax, data, "overhead_sec")
    ax.axhline(0, color=MUTED, linewidth=1)
    ax.set_ylabel("Total overhead T_o = p*T_P - T_S (seconds)")
    ax.set_title("Total overhead T_o vs. p")
    ax.legend(loc="upper left", title="Problem size")
    _end_labels(ax, data, "overhead_sec")


PLOTS = [
    ("1_time_vs_p.png", plot_time),
    ("2_speedup_vs_p.png", plot_speedup),
    ("3_efficiency_vs_p.png", plot_eff),
    ("4_overhead_vs_p.png", plot_overhead),
]


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    data = load()
    for fname, fn in PLOTS:
        fig, ax = plt.subplots(figsize=(7, 4.6))
        fn(ax, data)
        fig.tight_layout()
        fig.savefig(FIG_DIR / fname)
        plt.close(fig)
        print(f"Saved -> figures/{fname}")

    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5))
    for ax, (_, fn) in zip(axes.flat, PLOTS):
        fn(ax, data)
    fig.suptitle("Monte-Carlo pi: parallel performance dashboard (Python multiprocessing)",
                 fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(FIG_DIR / "5_dashboard.png")
    plt.close(fig)
    print("Saved -> figures/5_dashboard.png")


if __name__ == "__main__":
    main()
