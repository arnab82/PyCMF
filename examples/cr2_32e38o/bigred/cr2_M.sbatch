#!/bin/bash
# One M of the Cr2 (32e,38o) def2-SVP study on Big Red 200: TPSCI 1e-3 -> 8e-4 -> 6e-4 (PT2 at 6e-4 only),
# TPSCI-PDFT on the 6e-4 RDMs, PT1-cMF in the same cluster states, PT1-cMF-PDFT. Submit with submit.sh, which sets
# M, the memory, the cores and the time; resubmitting the same M continues from the saved checkpoints.
#SBATCH -J cr2_M
#SBATCH -p general
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -o %x_%j.out
set -uo pipefail
: "${M:?submit with --export=ALL,M=<M>}"
WORKDIR=${WORKDIR:-/N/scratch/$USER/cr2_svp}
cd "$SLURM_SUBMIT_DIR/.."                 # examples/cr2_32e38o, where queue_svp.sh and svp -> $WORKDIR/svp are
module load "${JULIA_MODULE:-julia}" "${PYTHON_MODULE:-python}"
source "$WORKDIR/venv/bin/activate"

mem_gb=$(( SLURM_MEM_PER_NODE / 1024 ))
export TPSCHEM=$WORKDIR/TPSChem.jl
export THREADS=$SLURM_CPUS_PER_TASK
export HEAP=$(( mem_gb * 85 / 100 ))G                  # Julia heap target, below the job's memory
export TPSCI_MAX_MEM_CI=$(( mem_gb / 4 ))              # GB for the dense CI Hamiltonian; beyond it, matrix-free
export PDFT_MEM=$(( mem_gb * 1024 / 2 ))               # MB for pyscf in the PDFT steps
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
export JULIA_PKG_OFFLINE=true                          # packages were installed by setup.sh

echo "${DIR:-svp} M = $M on $(hostname), $THREADS threads, ${mem_gb} GB, heap $HEAP, max_mem_ci $TPSCI_MAX_MEM_CI GB, $(date)"
./queue_svp.sh "$M"
status=$?
echo "M = $M finished with status $status, $(date)"
grep -h "^t02" "${DIR:-svp}/M$M/summary.txt" 2>/dev/null
cat "${DIR:-svp}/PT1_M$M/summary.txt" 2>/dev/null
exit $status
