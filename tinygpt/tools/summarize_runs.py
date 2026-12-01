#!/usr/bin/env python3
"""Summarize logs written by bench_job.sh as Markdown tables.

    python3 tools/summarize_runs.py results/*.log [--baseline serial]

Runs are grouped by their label (the "# label=" header, else the file name up
to the first "_"). For each label it prints the median, min and max of the
main timings over the runs, and the median per-operation training profile.
With more than one label, it adds the speedup of every label over the
baseline label (median against median).

Standard library only.
"""
import argparse
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

KV = re.compile(r"(\w+)=(\S+)")

# (key in the log, column title, digits)
MAIN_METRICS = [
    ("training_time_ms", "training time [ms]", 1),
    ("training_ms_per_update", "per update [ms]", 2),
    ("training_characters_per_second", "chars/s", 1),
    ("teacher_forced_eval_time_ms", "TF eval [ms]", 1),
    ("generation_time_ms", "generation [ms]", 1),
    ("total_time_ms", "total [ms]", 1),
    ("test_command_next_char_accuracy", "next-char acc", 4),
    ("exact_command_match_rate", "exact match", 4),
]


def to_float(s):
    try:
        return float(s)
    except ValueError:
        return None


def parse_log(path):
    """Returns (label, header, metrics, profile) of one log.

    profile maps ("section"|"group"|"phase", name) -> {"time_ms", "share", "gflops"}
    for the training profile only.
    """
    label = path.name.split("_")[0]
    header, metrics, profile = {}, {}, {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("# "):
            for k, v in KV.findall(line):
                header[k] = v
            if line.startswith("# label="):
                label = line[len("# label="):].strip()
            continue
        if line.startswith("profile[train]"):
            kv = dict(KV.findall(line))
            for kind in ("section", "group", "phase"):
                if kind in kv:
                    key = (kind, kv[kind])
                    break
            else:
                key = ("other", "unaccounted")
            profile[key] = {k: to_float(kv[k]) for k in ("time_ms", "share", "gflops") if k in kv}
            continue
        if line.startswith(("profile[", "step ", "example_")):
            continue
        for k, v in KV.findall(line):
            x = to_float(v)
            if x is not None:
                metrics[k] = x
    return label, header, metrics, profile


def stats(values):
    values = [v for v in values if v is not None]
    if not values:
        return None
    return statistics.median(values), min(values), max(values)


def fmt(x, digits):
    return "-" if x is None else f"{x:,.{digits}f}"


def print_label(label, runs):
    print(f"## {label} ({len(runs)} runs)\n")
    hosts = sorted({r[1].get("host", "?") for r in runs})
    commits = sorted({r[1].get("git_commit", "?") for r in runs})
    print(f"hosts: {', '.join(hosts)}  \ncommits: {', '.join(commits)}\n")

    print("| metric | median | min | max | spread |")
    print("|---|---:|---:|---:|---:|")
    for key, title, d in MAIN_METRICS:
        s = stats([r[2].get(key) for r in runs])
        if s is None:
            continue
        med, lo, hi = s
        spread = f"{(hi - lo) / med * 100:.1f}%" if med else "-"
        print(f"| {title} | {fmt(med, d)} | {fmt(lo, d)} | {fmt(hi, d)} | {spread} |")
    print()

    keys = []
    for r in runs:
        for k in r[3]:
            if k not in keys:
                keys.append(k)
    if not keys:
        return
    print("Training profile (median over runs; share = fraction of training time)\n")
    print("| kind | name | time [ms] | share | GFLOP/s |")
    print("|---|---|---:|---:|---:|")
    for kind, name in keys:
        vals = [r[3].get((kind, name), {}) for r in runs]
        t = stats([v.get("time_ms") for v in vals])
        sh = stats([v.get("share") for v in vals])
        gf = stats([v.get("gflops") for v in vals])
        print(f"| {kind} | {name} | {fmt(t and t[0], 1)} | "
              f"{'-' if sh is None else f'{sh[0] * 100:.1f}%'} | {fmt(gf and gf[0], 2)} |")
    print()


def print_speedups(by_label, baseline):
    base = stats([r[2].get("training_time_ms") for r in by_label[baseline]])
    if base is None:
        return
    print(f"## Speedup over `{baseline}` (median training time)\n")
    print("| label | runs | training time [ms] | speedup |")
    print("|---|---:|---:|---:|")
    for label, runs in by_label.items():
        s = stats([r[2].get("training_time_ms") for r in runs])
        if s is None:
            continue
        print(f"| {label} | {len(runs)} | {fmt(s[0], 1)} | {base[0] / s[0]:.2f}x |")
    print()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("logs", nargs="+", type=Path)
    ap.add_argument("--baseline", default="serial", help="label to compute speedups against")
    args = ap.parse_args()

    by_label = defaultdict(list)
    for p in args.logs:
        run = parse_log(p)
        if "training_time_ms" not in run[2]:
            print(f"skipping {p}: no training_time_ms (run did not finish?)", file=sys.stderr)
            continue
        by_label[run[0]].append(run)
    if not by_label:
        sys.exit("no complete runs")

    for label, runs in by_label.items():
        print_label(label, runs)
    if len(by_label) > 1 and args.baseline in by_label:
        print_speedups(by_label, args.baseline)


if __name__ == "__main__":
    main()
