#!/usr/bin/env python3
"""Figure of the serial inference baseline, from the CSV of summarize_runs.py.

    python3 tools/summarize_runs.py results/serial_t1_*.log --csv summary_serial.csv
    python3 tools/plot_serial.py summary_serial.csv figures/

Writes figures/serial_breakdown.png and .svg: where the serial inference time goes.
Needs matplotlib.
"""
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#a3a29c"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
})


def load(path):
    m = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["mode"] == "infer" and r["label"] == "serial" and r["threads"] == "1":
                m[r["metric"]] = (float(r["median"]), float(r["min"]), float(r["max"]), int(r["runs"]))
    return m


def breakdown(m, out):
    runs = m["inference_time_ms"][3]
    rows = []  # (y label, tag, total seconds)
    for label, tag, key in [("Teacher-forced eval\n(600 lines, batch 8)", "eval",
                             "teacher_forced_eval_time_ms"),
                            ("Generation\n(600 lines, KV cache)", "gen", "generation_time_ms")]:
        rows.append((label, tag, m[key][0] / 1000))

    fig, ax = plt.subplots(figsize=(10, 3.8))
    h = 0.5
    for y, (label, tag, total) in zip([1, 0], rows):
        lin = m[f"{tag}_ms:linear"][0] / 1000
        att = m[f"{tag}_ms:attention"][0] / 1000
        other = total - lin - att
        left = 0
        for val, color, name in [(lin, BLUE, "linear"), (att, ORANGE, "attention"),
                                 (other, AQUA, "other")]:
            ax.barh(y, val - 0.03, left=left, height=h, color=color,
                    label=name if y == 1 else None)
            if val / total > 0.08:
                ax.text(left + val / 2, y, f"{name}\n{val:.2f} s ({val / total:.0%})",
                        ha="center", va="center", color="white", fontsize=11)
            left += val
        ax.text(total + 0.15, y, f"{total:.2f} s", va="center", color=INK)

    ax.set_yticks([1, 0], [r[0] for r in rows])
    ax.set_xlabel(f"Time [s]  (serial, 1 Grace core, median of {runs} runs)")
    ax.set_xlim(0, max(r[2] for r in rows) * 1.12)
    ax.xaxis.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, frameon=False,
              handlelength=1.2, columnspacing=1.5)
    fig.suptitle("Serial inference time breakdown", x=0.01, ha="left", fontsize=14)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(out / f"serial_breakdown.{ext}", dpi=200)
    plt.close(fig)


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    m = load(sys.argv[1])
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    breakdown(m, out)
    print(f"wrote {out}/serial_breakdown.png and .svg")


if __name__ == "__main__":
    main()
