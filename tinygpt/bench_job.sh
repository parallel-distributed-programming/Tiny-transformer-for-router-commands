#!/bin/bash
#PBS -q lecture-mig
#PBS -l select=1
#PBS -l walltime=12:00
#PBS -W group_list=gt81
#PBS -j oe
# Timed runs of one ALREADY BUILT binary (this job does not compile anything,
# so editing the source after qsub does not change what is measured).
# Normally submitted by tools/submit_bench.sh, which copies the binary to
# snapshots/ first. Each run writes results/<LABEL>_t<threads>_r<rep>_<date>_<job>.log
# with a header (machine, binary, commit, threads, arguments).
#
# Settings come from RUN_FILE (qsub -v RUN_FILE=...), a shell file written by
# submit_bench.sh, or directly from qsub -v for simple cases:
#   BIN        binary to run (required)
#   LABEL      name of the variant in the results (default: serial)
#   THREADS    OMP_NUM_THREADS values to sweep, space separated (default: 1)
#   REPS       repetitions of the whole sweep (default: 1)
#   ARGS       program options (optional)
#   GIT_COMMIT, GIT_DIRTY  recorded as given
module purge && module load nvidia/25.9 cuda/12.9 && PATH=/work/gt81/share/env/llvm/bin:$PATH
cd "${PBS_O_WORKDIR:-.}" || exit 1
# shellcheck disable=SC1090
[ -n "$RUN_FILE" ] && source "$RUN_FILE"

[ -x "$BIN" ] || { echo "BIN=$BIN is not an executable (build with make first)"; exit 1; }
label=${LABEL:-serial}
threads_list=${THREADS:-1}
reps=${REPS:-1}
args=${ARGS:-}
# Keep each thread on its own core, packed together (less run-to-run noise).
export OMP_PROC_BIND=${OMP_PROC_BIND:-close} OMP_PLACES=${OMP_PLACES:-cores}
mkdir -p results weights
job=${PBS_JOBID%%.*}
job=${job:-local}

for r in $(seq 1 "$reps"); do
  for t in $threads_list; do
    out="results/${label}_t${t}_r${r}_$(date +%Y%m%d-%H%M%S)_${job}.log"
    {
      echo "# label=$label"
      echo "# threads=$t rep=$r"
      echo "# date=$(date -Iseconds)"
      echo "# host=$(hostname)"
      echo "# bin=$BIN md5=$(md5sum < "$BIN" | cut -c1-12)"
      echo "# git_commit=${GIT_COMMIT:-unknown} uncommitted_files=${GIT_DIRTY:-unknown}"
      echo "# cxx=$(clang++ --version | head -1)"
      echo "# nproc=$(nproc) omp_num_threads=$t omp_proc_bind=$OMP_PROC_BIND omp_places=$OMP_PLACES"
      echo "# args=$args"
      lscpu | sed 's/^/# lscpu: /'
    } > "$out"
    # shellcheck disable=SC2086  # args is a list of options
    OMP_NUM_THREADS=$t /usr/bin/time -f "wall_s=%e max_rss_kb=%M" "$BIN" $args >> "$out" 2>&1
    echo "wrote $out"
  done
done
