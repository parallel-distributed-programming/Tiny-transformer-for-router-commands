#!/bin/bash
#PBS -q lecture-mig
#PBS -l select=1
#PBS -l walltime=12:00
#PBS -W group_list=gt81
#PBS -j oe
# One timed run of ./tinygpt; the full log goes to results/<LABEL>_<date>_<job>.log
# together with the machine, compiler and git commit it ran with.
#
# Build and check once first (so that concurrent jobs do not all rebuild):
#   qsub run_job.sh
# Then submit several runs and summarize them:
#   for i in 1 2 3 4 5; do qsub bench_job.sh; done
#   python3 tools/summarize_runs.py results/*.log
#
# Later variants: give them a label (and program options if needed), e.g.
#   qsub -v LABEL=omp_linear,OMP_NUM_THREADS=8 bench_job.sh
#   qsub -v LABEL=serial_small,ARGS="--steps 2000" bench_job.sh
module purge && module load nvidia/25.9 cuda/12.9 && PATH=/work/gt81/share/env/llvm/bin:$PATH
cd "$PBS_O_WORKDIR" || exit 1

label=${LABEL:-serial}
mkdir -p results
out="results/${label}_$(date +%Y%m%d-%H%M%S)_${PBS_JOBID%%.*}.log"
{
  echo "# label=$label"
  echo "# date=$(date -Iseconds)"
  echo "# host=$(hostname)"
  echo "# git_commit=$(git rev-parse --short HEAD) uncommitted_files=$(git status --porcelain | wc -l)"
  echo "# cxx=$(clang++ --version | head -1)"  # the Makefile's default compiler
  echo "# nproc=$(nproc) omp_num_threads=${OMP_NUM_THREADS:-unset}"
  echo "# args=$ARGS"
  lscpu | sed 's/^/# lscpu: /'
} > "$out"

make -s || exit 1
# shellcheck disable=SC2086  # ARGS is a list of options
/usr/bin/time -f "wall_s=%e max_rss_kb=%M" ./tinygpt $ARGS >> "$out" 2>&1
echo "wrote $out"
