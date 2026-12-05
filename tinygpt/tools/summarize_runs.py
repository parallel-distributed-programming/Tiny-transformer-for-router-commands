#!/usr/bin/env python3
"""Summarize logs written by bench_job.sh as Markdown tables (and CSV for plots).

    python3 tools/summarize_runs.py results/*.log [--baseline serial] [--csv out.csv] [--detail]

Every finished run (one log) is put in a group (mode, label, threads):
  mode    "infer" for runs with --load-weights (no training), else "train"
  label   the "# label=" header (else the file name up to the first "_")
  threads omp_max_threads printed by the program (1 for builds without OpenMP)

Printed per mode:
  1. one row per (label, threads): median times over the runs, speedups over
     the baseline (label --baseline, 1 thread, median against median), and the
     exact-match rate (it should not change when parallelizing);
  2. the per-operation-group profile of the teacher-forced evaluation, of
     the generation (and of training, for training runs), median time in ms;
  3. with --detail: every group's metrics with min / max / spread.
--csv writes the same medians (with min and max) in long format:
  mode,label,threads,runs,metric,median,min,max

Standard library only.
"""
import argparse
import csv
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

KV = re.compile(r"(\w+)=(\S+)")

# (key in the log, column title, digits)
TIME_METRICS = [
    ("training_time_ms", "training [ms]", 1),
    ("teacher_forced_eval_time_ms", "TF eval [ms]", 1),
    ("generation_time_ms", "generation [ms]", 1),
    ("inference_time_ms", "inference [ms]", 1),
]
OTHER_METRICS = [
    ("training_characters_per_second", "train chars/s", 1),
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
    """Returns a dict: label, threads, mode, header, metrics, profile.

    profile maps (tag, kind, name) -> {"time_ms", "share", "gflops"}, where tag
    is "train" or "eval" and kind is "section", "group", "phase" or "other".
    """
    run = {"path": path, "label": path.name.split("_")[0], "header": {}, "metrics": {},
           "profile": {}, "threads": None}
    header_threads = None
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("# "):
            for k, v in KV.findall(line):
                run["header"][k] = v
            if line.startswith("# label="):
                run["label"] = line[len("# label="):].strip()
            if line.startswith("# threads="):
                header_threads = int(KV.findall(line)[0][1])
            continue
        m = re.match(r"profile\[(\w+)\]", line)
        if m:
            kv = dict(KV.findall(line))
            for kind in ("section", "group", "phase"):
                if kind in kv:
                    key = (m.group(1), kind, kv[kind])
                    break
            else:
                key = (m.group(1), "other", "unaccounted")
            run["profile"][key] = {k: to_float(kv[k]) for k in ("time_ms", "share", "gflops")
                                   if k in kv}
            continue
        if line.startswith(("step ", "example_")):
            continue
        if line.startswith("build_variant="):
            run["threads"] = int(dict(KV.findall(line))["omp_max_threads"])
            continue
        for k, v in KV.findall(line):
            x = to_float(v)
            if x is not None:
                run["metrics"][k] = x
    if run["threads"] is None:  # logs from before the variant builds: serial code
        run["threads"] = header_threads or 1
    run["mode"] = "train" if "training_time_ms" in run["metrics"] else "infer"
    return run


def stats(values):
    values = [v for v in values if v is not None]
    if not values:
        return None
    return statistics.median(values), min(values), max(values)


def fmt(x, digits):
    return "-" if x is None else f"{x:,.{digits}f}"


def profile_groups(runs, tag):
    names = []
    for r in runs:
        for (t, kind, name) in r["profile"]:
            if t == tag and kind in ("group", "other") and name not in names:
                names.append(name)
    return names


def profile_median(runs, tag, name, field="time_ms"):
    vals = []
    for r in runs:
        for kind in ("group", "other"):
            v = r["profile"].get((tag, kind, name))
            if v is not None:
                vals.append(v.get(field))
    return stats(vals)


def print_mode(mode, groups, baseline, rows_out):
    keys = sorted(groups, key=lambda k: (k[0] != baseline, k[0], k[1]))
    time_metrics = [m for m in TIME_METRICS
                    if any(r["metrics"].get(m[0]) is not None for k in keys for r in groups[k])]
    base_key = (baseline, 1)
    base = {m[0]: stats([r["metrics"].get(m[0]) for r in groups[base_key]])
            for m in time_metrics} if base_key in groups else {}

    title = "inference only (--load-weights)" if mode == "infer" else "training + inference"
    print(f"# {title}\n")
    if base:
        print(f"speedup = median time of `{baseline}` (1 thread) / median time of the row\n")
    cols = ["label", "threads", "runs"]
    for _, t, _ in time_metrics:
        cols.append(t)
        if base:
            cols.append("speedup")
    cols.append("exact match")
    print("| " + " | ".join(cols) + " |")
    print("|---|---:|---:|" + "---:|" * (len(cols) - 3))
    for key in keys:
        runs = groups[key]
        cells = [key[0], str(key[1]), str(len(runs))]
        for mkey, _, d in time_metrics:
            s = stats([r["metrics"].get(mkey) for r in runs])
            cells.append(fmt(s and s[0], d))
            if base:
                b = base.get(mkey)
                cells.append(f"{b[0] / s[0]:.2f}x" if (b and s and s[0]) else "-")
        ex = stats([r["metrics"].get("exact_command_match_rate") for r in runs])
        cells.append(fmt(ex and ex[0], 4))
        print("| " + " | ".join(cells) + " |")
        for mkey, _, _ in time_metrics + OTHER_METRICS:
            s = stats([r["metrics"].get(mkey) for r in runs])
            if s:
                rows_out.append([mode, key[0], key[1], len(runs), mkey, *s])
    print()

    for tag in ("eval", "gen", "train"):
        all_runs = [r for k in keys for r in groups[k]]
        names = profile_groups(all_runs, tag)
        if not names:
            continue
        what = {"eval": "teacher-forced evaluation", "gen": "generation",
                "train": "training"}[tag]
        print(f"Profile of the {what}: median time [ms] per operation group\n")
        print("| label | threads | " + " | ".join(names) + " |")
        print("|---|---:|" + "---:|" * len(names))
        for key in keys:
            cells = [key[0], str(key[1])]
            for name in names:
                s = profile_median(groups[key], tag, name)
                cells.append(fmt(s and s[0], 1))
                if s:
                    rows_out.append([mode, key[0], key[1], len(groups[key]),
                                     f"{tag}_ms:{name}", *s])
            print("| " + " | ".join(cells) + " |")
        print()


def print_detail(mode, key, runs):
    print(f"## {mode}: {key[0]}, {key[1]} threads ({len(runs)} runs)\n")
    commits = sorted({r["header"].get("git_commit", "?") for r in runs})
    bins = sorted({r["header"].get("bin", "?") for r in runs})
    print(f"commits: {', '.join(commits)}  \nbinaries: {', '.join(bins)}\n")
    print("| metric | median | min | max | spread |")
    print("|---|---:|---:|---:|---:|")
    for key_, title, d in TIME_METRICS + OTHER_METRICS:
        s = stats([r["metrics"].get(key_) for r in runs])
        if s is None:
            continue
        med, lo, hi = s
        spread = f"{(hi - lo) / med * 100:.1f}%" if med else "-"
        print(f"| {title} | {fmt(med, d)} | {fmt(lo, d)} | {fmt(hi, d)} | {spread} |")
    print()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("logs", nargs="+", type=Path)
    ap.add_argument("--baseline", default="serial", help="label to compute speedups against")
    ap.add_argument("--csv", type=Path, help="also write the medians to this CSV file")
    ap.add_argument("--detail", action="store_true", help="per-group min / max / spread")
    args = ap.parse_args()

    by_mode = defaultdict(lambda: defaultdict(list))
    for p in args.logs:
        run = parse_log(p)
        if "total_time_ms" not in run["metrics"]:
            print(f"skipping {p}: no total_time_ms (run did not finish?)", file=sys.stderr)
            continue
        by_mode[run["mode"]][(run["label"], run["threads"])].append(run)
    if not by_mode:
        sys.exit("no complete runs")

    rows = []
    for mode in ("infer", "train"):
        if mode in by_mode:
            print_mode(mode, by_mode[mode], args.baseline, rows)
    if args.detail:
        for mode, groups in by_mode.items():
            for key in sorted(groups):
                print_detail(mode, key, groups[key])
    if args.csv:
        with args.csv.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["mode", "label", "threads", "runs", "metric", "median", "min", "max"])
            w.writerows(rows)
        print(f"wrote {args.csv}", file=sys.stderr)


if __name__ == "__main__":
    main()
