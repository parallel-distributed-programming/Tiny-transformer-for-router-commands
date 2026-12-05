#!/bin/bash
#PBS -q lecture-mig
#PBS -l select=1
#PBS -l walltime=12:00
#PBS -W group_list=gt81
#PBS -j oe
# Build every variant and run its correctness checks on a compute node
# (submit from this directory):   qsub run_job.sh
# The OpenMP variants are checked with several thread counts, because races
# often show up only with more than one thread.
module purge && module load nvidia/25.9 cuda/12.9 && PATH=/work/gt81/share/env/llvm/bin:$PATH
cd "$PBS_O_WORKDIR" || exit 1
make -s || exit 1
status=0
for chk in build/*/check; do
  for t in 1 4 18; do
    [ "$chk" = build/serial/check ] && [ $t != 1 ] && continue
    echo "== $chk  OMP_NUM_THREADS=$t"
    OMP_NUM_THREADS=$t "$chk" || status=1
  done
done
exit $status
