#!/bin/bash
# One job of the Cr2 def2-SVP threshold scan (submit_scan.sh): STEP=scan runs queue_scan.sh (TPSCI 1e-3 -> 4e-4,
# thresh_foi = thresh / 100, PT2 and TPSCI-PDFT at every threshold) at one M; STEP=pt1 runs queue_pt1.sh (PT1-cMF and
# PT1-cMF-PDFT) at one M. Resubmitting the same job continues from the saved checkpoints.
#SBATCH -p general
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -o %x_%j.out
set -uo pipefail
: "${M:?submit with --export=ALL,M=<M>,STEP=scan|pt1}"
: "${STEP:?STEP=scan or pt1}"
WORKDIR=${WORKDIR:-/N/scratch/$USER/cr2_svp}
cd "$SLURM_SUBMIT_DIR/.."                 # examples/cr2_32e38o; svp -> $WORKDIR/svp
module load "${JULIA_MODULE:-julia}" "${PYTHON_MODULE:-python}"
source "$WORKDIR/venv/bin/activate"

mem_gb=$(( SLURM_MEM_PER_NODE / 1024 ))
export TPSCHEM=$WORKDIR/TPSChem.jl
export THREADS=$SLURM_CPUS_PER_TASK
export HEAP=$(( mem_gb * 85 / 100 ))G
export TPSCI_MAX_MEM_CI=$(( mem_gb / 4 ))
export PDFT_MEM=$(( mem_gb * 1024 / 2 ))
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
export JULIA_PKG_OFFLINE=true
export TPSCI_FOIS_RATIO=${TPSCI_FOIS_RATIO:-100}
[ -n "${TPSCI_FOIS:-}" ] && def_thr=1e-3,8e-4,6e-4,4e-4,2e-4,1e-4 || def_thr=1e-3,8e-4,6e-4,4e-4
export TPSCI_THRESHS=${TPSCI_THRESHS:-$def_thr}
export DIR=${DIR:-svp}
export TPSCI_NROOTS=${NROOTS:-4} TPSPT1_NROOTS=${NROOTS:-4}
export TPSCI_FOIS=${TPSCI_FOIS:-}          # fixed thresh_foi (e.g. 1e-6) instead of thresh / ratio
if [ -n "$TPSCI_FOIS" ]; then OUT=$DIR/scan_foi$TPSCI_FOIS; foi_desc="$TPSCI_FOIS (fixed)"
else OUT=$DIR/scan_f$TPSCI_FOIS_RATIO; foi_desc="thresh / $TPSCI_FOIS_RATIO"; fi

echo "$DIR: $STEP M = $M, ${TPSCI_NROOTS} roots, on $(hostname), $THREADS threads, ${mem_gb} GB, heap $HEAP, max_mem_ci $TPSCI_MAX_MEM_CI GB, $(date)"
if [ "$STEP" = scan ]; then
    echo "thresholds $TPSCI_THRESHS, thresh_foi = $foi_desc, PT2 + PDFT at each threshold"
    OUT=$OUT ./queue_scan.sh "$M"; status=$?
    cat "$OUT/M$M/summary.txt" 2>/dev/null
else
    # own cluster states (BASES_FROM points nowhere): the scan job of the same M may still be writing its bases
    OUT=$OUT BASES_FROM=/nonexistent ./queue_pt1.sh "$M"; status=$?
    cat "$OUT/PT1_M$M/summary.txt" 2>/dev/null
fi
echo "$STEP M = $M finished with status $status, $(date)"
exit $status
