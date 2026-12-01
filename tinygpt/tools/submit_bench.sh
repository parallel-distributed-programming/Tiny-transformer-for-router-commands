#!/bin/bash
# Submit one benchmark job for one build variant.
#
#   tools/submit_bench.sh VARIANT "THREADS" REPS [LABEL] [-- program options]
#
# Examples (run from the tinygpt directory, after `make`):
#   # once: train with the serial code and save the weights (about 5 min)
#   tools/submit_bench.sh serial 1 1 train -- --save-weights weights/default.bin
#   # inference only, serial baseline, 5 repetitions
#   tools/submit_bench.sh serial 1 5 -- --load-weights weights/default.bin
#   # inference only, linear stage, thread sweep, 5 repetitions
#   tools/submit_bench.sh linear "1 2 4 8 12 18" 5 -- --load-weights weights/default.bin
#
# What it does:
#   1. refuses to run if build/VARIANT/tinygpt is out of date (run make);
#   2. copies the binary to snapshots/ (so rebuilding later does not change
#      what the queued job runs) and writes the settings to snapshots/*.run;
#   3. qsub bench_job.sh, which runs REPS x (each thread count) in ONE job.
# LABEL defaults to VARIANT. Inference-only runs (with --load-weights) and
# training runs are kept apart by tools/summarize_runs.py automatically.
set -euo pipefail
cd "$(dirname "$0")/.."

if [ $# -lt 3 ]; then
  sed -n '2,20p' "$0"
  exit 1
fi
variant=$1 threads=$2 reps=$3
shift 3
label=$variant
if [ $# -gt 0 ] && [ "$1" != "--" ]; then
  case $1 in
    -*) echo "program options go after \"--\", e.g."
        echo "  $0 $variant \"$threads\" $reps -- $*"
        exit 1 ;;
  esac
  label=$1; shift
fi
[ $# -gt 0 ] && [ "$1" = "--" ] && shift
args="$*"

bin=build/$variant/tinygpt
[ -x "$bin" ] || { echo "no $bin (variants: see VARIANTS in Makefile; run make)"; exit 1; }
if ! make -q "$bin" 2>/dev/null; then
  echo "$bin is older than the source; run make first"; exit 1
fi
if [ "$variant" = serial ] && [ "$threads" != 1 ]; then
  echo "note: the serial build has no OpenMP; using THREADS=1"; threads=1
fi

commit=$(git rev-parse --short HEAD 2>/dev/null || echo none)
dirty=$(git status --porcelain --untracked-files=no 2>/dev/null | wc -l)
stamp=$(date +%Y%m%d-%H%M%S)
mkdir -p snapshots
snap=snapshots/${label}_${stamp}_${commit}
cp "$bin" "$snap"
[ "$dirty" -gt 0 ] && git diff HEAD > "$snap.diff"  # the uncommitted changes it was built from
# Settings for bench_job.sh (a file, because qsub -v mangles spaces and commas).
{
  printf 'BIN=%q\n' "$snap"
  printf 'LABEL=%q\n' "$label"
  printf 'THREADS=%q\n' "$threads"
  printf 'REPS=%q\n' "$reps"
  printf 'ARGS=%q\n' "$args"
  printf 'GIT_COMMIT=%q\n' "$commit"
  printf 'GIT_DIRTY=%q\n' "$dirty"
} > "$snap.run"

qsub -v "RUN_FILE=$snap.run" bench_job.sh
echo "submitted: $snap  threads=[$threads] reps=$reps args=[$args]"
