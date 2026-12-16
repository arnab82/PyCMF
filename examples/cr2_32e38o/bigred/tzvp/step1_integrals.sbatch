#!/bin/bash
# Step 1 of the def2-TZVP pipeline: ROHF (started from the def2-SVP ROHF, projected), ooCMF (Newton) of the (32e,38o)
# space, integrals for TPSCI. 1197 AOs; the density-fitting tensor alone is 19 GB. Both ROHF and ooCMF save every
# iteration, so a job stopped by its time limit is resubmitted as it is (submit_tzvp.sh 1).
#
# Writes $WORKDIR/tzvp: rohf.chk, cmf_orbitals.npy, cmf_32e38o.npz, orbitals.npz, integrals.log, pycmf.log
#SBATCH -J cr2_tzvp_ints
#SBATCH -p general
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -o %x_%j.out
set -uo pipefail
WORKDIR=${WORKDIR:-/N/scratch/$USER/cr2_svp}
cd "$SLURM_SUBMIT_DIR/../.."              # examples/cr2_32e38o, where tzvp -> $WORKDIR/tzvp is
module load "${PYTHON_MODULE:-python}" 2>/dev/null
source "$WORKDIR/venv/bin/activate"

mem_mb=$SLURM_MEM_PER_NODE
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
echo "TZVP integrals on $(hostname), $SLURM_CPUS_PER_TASK cores, $(( mem_mb / 1024 )) GB, $(date)"
python3 -u make_integrals.py --basis def2-tzvp --out tzvp --guess-chk svp/rohf.chk \
    --conv-tol-grad "${CONV_TOL_GRAD:-1e-5}" --max-memory $(( mem_mb * 85 / 100 )) --threads "$SLURM_CPUS_PER_TASK" \
    >> tzvp/integrals.log 2>&1
status=$?
echo "finished with status $status, $(date)"
tail -5 tzvp/integrals.log
exit $status
