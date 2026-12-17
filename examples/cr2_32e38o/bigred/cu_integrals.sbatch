#!/bin/bash
# Cu acetate (66e,68o)/def2-SVP integrals on Big Red: make_integrals.py --system cu_acetate in $WORKDIR/cu_svp, from the
# ROHF and the converged ooCMF orbitals of the cloud run (inputs_cu/, copied there by submit_cu.sh), so ooCMF only
# re-converges (cloud: E(cMF) = -4338.7772571733). Writes cmf_66e68o.npz, orbitals.npz.
#SBATCH -p general
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -o %x_%j.out
set -uo pipefail
WORKDIR=${WORKDIR:-/N/scratch/$USER/cr2_svp}
cd "$SLURM_SUBMIT_DIR/.."
module load "${JULIA_MODULE:-julia}" "${PYTHON_MODULE:-python}"
source "$WORKDIR/venv/bin/activate"
mem_mb=$SLURM_MEM_PER_NODE
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
echo "Cu acetate integrals on $(hostname), $SLURM_CPUS_PER_TASK threads, $mem_mb MB, $(date)"
python3 -u make_integrals.py --system cu_acetate --out cu_svp --max-memory $(( mem_mb * 80 / 100 )) \
    --threads $SLURM_CPUS_PER_TASK
status=$?
cat cu_svp/summary.json
echo "E(cMF) of the cloud run: -4338.777257173288"
exit $status
