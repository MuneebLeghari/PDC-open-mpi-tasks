"""
Render the saved terminal logs (Q1/outputs/*.txt, Q2/outputs/*.txt) as
terminal-style PNG screenshots in Q1/screenshots and Q2/screenshots.
The logs are the exact stdout of the mpirun commands (see run_q1.sh / run_q2.sh).

Usage:  python tools/render_screenshots.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent.parent
import subprocess
try:
    PROMPT_ID = subprocess.run(["wsl", "-e", "bash", "-c", "echo $(whoami)@$(hostname)"], capture_output=True, text=True, timeout=30).stdout.strip() or "user@ubuntu"
except Exception:
    PROMPT_ID = "user@ubuntu"
BG, FG, PROMPT, OK = "#1e1e1e", "#d4d4d4", "#6ee26e", "#4fc1ff"


def render(txt: Path, png: Path, title: str) -> None:
    lines = txt.read_text().rstrip("\n").splitlines()
    width = max(60, max(len(l) for l in lines) + 4)
    h = 0.6 + 0.22 * (len(lines) + 2)
    fig = plt.figure(figsize=(width * 0.085, h), facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_axis_off(); ax.set_facecolor(BG)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    # title bar
    ax.add_patch(plt.Rectangle((0, 1 - 0.32 / h), 1, 0.32 / h, color="#3c3c3c"))
    for k, c in enumerate(["#ff5f56", "#ffbd2e", "#27c93f"]):
        ax.plot([0.02 + k * 0.022], [1 - 0.16 / h], marker="o", markersize=8, color=c)
    ax.text(0.5, 1 - 0.16 / h, f"{PROMPT_ID}: ~/PDCA4-23F-0663/{title}", color="#cccccc",
            ha="center", va="center", family="monospace", fontsize=9)
    y = 1 - (0.32 + 0.25) / h
    for line in lines:
        color = FG
        if line.startswith("$"):
            color = PROMPT
        elif "PASS" in line or "IDENTICAL" in line or "FINAL VALUE" in line or line.startswith("Total"):
            color = OK
        ax.text(0.012, y, line, color=color, family="monospace", fontsize=9.5, va="top")
        y -= 0.22 / h
    fig.savefig(png, facecolor=BG)
    plt.close(fig)


def main():
    for q in ("Q1", "Q2"):
        out_dir = BASE / q / "screenshots"
        out_dir.mkdir(exist_ok=True)
        for txt in sorted((BASE / q / "outputs").glob("*.txt")):
            png = out_dir / (txt.stem + ".png")
            render(txt, png, q)
            print("Saved", png.relative_to(BASE))


if __name__ == "__main__":
    main()
