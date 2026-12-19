#!/usr/bin/env python3
"""Figures of the OpenMP results, from the CSV of summarize_runs.py.

    python3 tools/summarize_runs.py --baseline serial --csv summary.csv results/*.log
    python3 tools/plot_parallel.py summary.csv figures/

Writes (png and svg):
  parallel_training_scaling   final build (all, no simd): training time and speedup
  parallel_training_steps     training time at 18 threads after each step, by section
  parallel_inference_scaling  final build: eval / generation speedup
  simd_comparison             all vs all + omp simd (kept separate on purpose)
Needs matplotlib.
"""
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e4e3df", "#ffffff"
BLUE, ORANGE, AQUA, YELLOW, GRAY = "#257de0", "#f47230", "#00b894", "#f2a600", "#a3a29c"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
})

THREADS = [1, 2, 4, 8, 12, 18]
FINAL_TRAIN, FINAL_INFER = "train_all_nosimd", "all_nosimd"
SIMD_TRAIN, SIMD_INFER = "train_all_ln", "all_ln"   # built at 01c5b16 (omp simd always on)
# Training runs at 18 threads, one per optimization step (label, y text).
STEPS = [
    ("train", "linear + attention fwd"),
    ("train_la_bwd", "+ attention bwd"),
    ("train_all", "+ elementwise (relu vec.)"),
    ("train_all_branch", "+ size branch outside OpenMP"),
    (FINAL_TRAIN, "+ layernorm  (final)"),
]
SECTIONS = [("linear", BLUE), ("attention", ORANGE), ("layernorm", AQUA),
            ("elementwise", YELLOW)]
OTHER = ["embedding", "loss", "batch", "optimizer", "unaccounted"]


def load(path):
    d = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            d[(r["mode"], r["label"], int(r["threads"]), r["metric"])] = float(r["median"])
    return d


def style(ax, grid="y"):
    getattr(ax, f"{grid}axis").grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)


def save(fig, out, name):
    for ext in ("png", "svg"):
        fig.savefig(out / f"{name}.{ext}", dpi=200)
    plt.close(fig)


def training_scaling(d, out):
    serial = d[("train", "serial", 1, "training_time_ms")] / 1000
    t = [d[("train", FINAL_TRAIN, p, "training_time_ms")] / 1000 for p in THREADS]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2))

    x = range(len(THREADS))
    a.bar(x, t, width=0.6, color=BLUE)
    for i, v in zip(x, t):
        a.text(i, v + 4, f"{v:.1f}", ha="center", color=INK, fontsize=10)
    a.axhline(serial, color=INK2, linewidth=1, linestyle="--")
    a.text(len(THREADS) - 0.5, serial + 4, f"serial {serial:.1f} s", ha="right",
           color=INK2, fontsize=10)
    a.set_xticks(list(x), [str(p) for p in THREADS])
    a.set_xlabel("Threads")
    a.set_ylabel("Training time [s]")
    a.set_ylim(0, serial * 1.12)
    a.set_title("(a) Training time", loc="left", fontsize=12)
    style(a)

    sp = [serial / v for v in t]
    b.plot(THREADS, THREADS, color=GRAY, linewidth=1.5, linestyle="--", label="ideal")
    b.plot(THREADS, sp, color=BLUE, linewidth=2, marker="o", markersize=7, label="all")
    b.annotate(f"{sp[-1]:.1f}x", (THREADS[-1], sp[-1]), textcoords="offset points",
               xytext=(0, -22), ha="center", color=INK)
    b.set_xticks(THREADS)
    b.set_xlabel("Threads")
    b.set_ylabel("Speedup vs serial")
    b.set_title("(b) Speedup", loc="left", fontsize=12)
    b.legend(frameon=False, loc="upper left")
    style(b)

    fig.suptitle("Training, all build (PAR_LINEAR + PAR_ATTN + PAR_OTHER)",
                 x=0.01, ha="left", fontsize=14)
    fig.text(0.01, 0.01, "Median of runs on one Miyabi-G Grace CPU (18 cores). "
             "Final loss and exact match (600/600) identical to serial.",
             color=INK2, fontsize=9)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save(fig, out, "parallel_training_scaling")


def training_steps(d, out):
    fig, ax = plt.subplots(figsize=(11, 4.6))
    h = 0.6
    n = len(STEPS)
    for k, (label, text) in enumerate(STEPS):
        y = n - 1 - k
        left = 0.0
        for name, color in SECTIONS:
            v = d[("train", label, 18, f"train_ms:{name}")] / 1000
            ax.barh(y, max(v - 0.08, 0.01), left=left, height=h, color=color,
                    label=name if k == 0 else None)
            if v > 2.5:
                ax.text(left + v / 2, y, f"{v:.1f}", ha="center", va="center",
                        color="white", fontsize=10)
            left += v
        v = sum(d[("train", label, 18, f"train_ms:{o}")] for o in OTHER) / 1000
        ax.barh(y, v, left=left, height=h, color=GRAY, label="other" if k == 0 else None)
        total = d[("train", label, 18, "training_time_ms")] / 1000
        ax.text(total + 0.6, y, f"{total:.1f} s", va="center", color=INK)
    ax.set_yticks(range(n), [s[1] for s in reversed(STEPS)])
    ax.set_xlabel("Training time at 18 threads [s]  (serial: "
                  f"{d[('train', 'serial', 1, 'training_time_ms')] / 1000:.0f} s)")
    ax.set_xlim(0, max(d[("train", s[0], 18, "training_time_ms")] for s in STEPS) / 1000 * 1.1)
    style(ax, "x")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=5, frameon=False,
              handlelength=1.2, columnspacing=1.5)
    fig.suptitle("Training time by section after each parallelization step",
                 x=0.01, ha="left", fontsize=14)
    fig.tight_layout()
    save(fig, out, "parallel_training_steps")


def inference_scaling(d, out):
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2))
    rows = [("teacher_forced_eval_time_ms", "eval (batch 8)", BLUE),
            ("generation_time_ms", "generation (batch 1)", ORANGE)]
    w = 0.38
    for j, (key, name, color) in enumerate(rows):
        serial = d[("infer", "serial", 1, key)] / 1000
        t = [d[("infer", FINAL_INFER, p, key)] / 1000 for p in THREADS]
        a.bar([i + (j - 0.5) * w for i in range(len(THREADS))], t, width=w - 0.04,
              color=color, label=name)
        b.plot(THREADS, [serial / v for v in t], color=color, linewidth=2, marker="o",
               markersize=7, label=name)
        sp = serial / t[-1]
        b.annotate(f"{sp:.1f}x", (THREADS[-1], sp), textcoords="offset points",
                   xytext=(0, -22 if j == 0 else 10), ha="center", color=INK)
    b.plot(THREADS, THREADS, color=GRAY, linewidth=1.5, linestyle="--", label="ideal")
    a.set_xticks(range(len(THREADS)), [str(p) for p in THREADS])
    a.set_xlabel("Threads")
    a.set_ylabel("Time for 600 test lines [s]")
    a.set_title("(a) Inference time", loc="left", fontsize=12)
    a.legend(frameon=False)
    style(a)
    b.set_xticks(THREADS)
    b.set_xlabel("Threads")
    b.set_ylabel("Speedup vs serial")
    b.set_title("(b) Speedup", loc="left", fontsize=12)
    b.legend(frameon=False, loc="upper left")
    style(b)
    fig.suptitle("Inference, all build", x=0.01, ha="left", fontsize=14)
    fig.tight_layout()
    save(fig, out, "parallel_inference_scaling")


def simd_comparison(d, out):
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(13, 4.2))
    builds = [(FINAL_TRAIN, "all", BLUE), (SIMD_TRAIN, "all + omp simd", ORANGE)]
    for label, name, color in builds:
        a.plot(THREADS, [d[("train", label, p, "training_time_ms")] / 1000 for p in THREADS],
               color=color, linewidth=2, marker="o", markersize=7, label=name)
        b.plot(THREADS, [d[("train", label, p, "train_ms:layernorm")] / 1000 for p in THREADS],
               color=color, linewidth=2, marker="o", markersize=7, label=name)
    t_all = d[("train", FINAL_TRAIN, 18, "training_time_ms")] / 1000
    t_simd = d[("train", SIMD_TRAIN, 18, "training_time_ms")] / 1000
    a.text(18, 60, f"18 threads:\nall {t_all:.1f} s\n+ simd {t_simd:.1f} s", ha="right",
           color=INK, fontsize=10)
    a.set_ylim(0)
    a.set_ylabel("Training time [s]")
    a.set_title("(a) Training time", loc="left", fontsize=12)
    b.set_ylabel("layernorm time in training [s]")
    b.set_ylim(0)
    b.set_title("(b) layernorm", loc="left", fontsize=12)
    for ax in (a, b):
        ax.set_xticks(THREADS)
        ax.set_xlabel("Threads")
        ax.legend(frameon=False)
        style(ax)

    rates = [d[("train", "serial", 1, "exact_command_match_rate")],
             d[("train", FINAL_TRAIN, 18, "exact_command_match_rate")],
             d[("train", SIMD_TRAIN, 18, "exact_command_match_rate")]]
    names = ["serial", "all", "all +\nomp simd"]
    c.bar(range(3), [r * 100 for r in rates], width=0.6, color=[GRAY, BLUE, ORANGE])
    for i, r in enumerate(rates):
        c.text(i, r * 100 + 2, f"{round(r * 600)}/600", ha="center", color=INK, fontsize=10)
    c.set_xticks(range(3), names)
    c.set_ylabel("Exact command match [%]")
    c.set_ylim(0, 112)
    c.set_title("(c) Accuracy after training", loc="left", fontsize=12)
    style(c)

    fig.suptitle("Effect of omp simd reductions in layernorm (PAR_SIMD)",
                 x=0.01, ha="left", fontsize=14)
    fig.text(0.01, 0.01, "The simd reductions reorder float sums; with lr 0.3 that changes "
             "the training trajectory (final loss 1.2e-4 -> 2.7e-2, 20/600 at every thread count).",
             color=INK2, fontsize=9)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save(fig, out, "simd_comparison")


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    d = load(sys.argv[1])
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    training_scaling(d, out)
    training_steps(d, out)
    inference_scaling(d, out)
    simd_comparison(d, out)
    print(f"wrote figures to {out}/")


if __name__ == "__main__":
    main()
