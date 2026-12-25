#!/bin/bash
# Cu acetate (66e,68o)/def2-TZVP integrals (744 AOs): ROHF started from the def2-SVP ROHF (projected), ooCMF (Newton,
# |g| < CONV_TOL_GRAD, default 1e-5) with the same clusters as SVP (Cu 3d4d x 2, acetate O 2p/C 2p/O 3p x 4), exact
# (aa|aa). ROHF and ooCMF save every iteration: a job stopped by its time limit is resubmitted as it is.
# Writes $WORKDIR/cu_tzvp: rohf.chk, cmf_orbitals.npy, cmf_66e68o.npz, orbitals.npz, summary.json, integrals.log
#SBATCH -p general
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -o %x_%j.out
set -uo pipefail
WORKDIR=${WORKDIR:-/N/scratch/$USER/cr2_svp}
cd "$SLURM_SUBMIT_DIR/.."                 # examples/cr2_32e38o; cu_tzvp -> $WORKDIR/cu_tzvp
module load "${JULIA_MODULE:-julia}" "${PYTHON_MODULE:-python}"
source "$WORKDIR/venv/bin/activate"
mem_mb=$SLURM_MEM_PER_NODE
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
echo "Cu acetate def2-TZVP integrals on $(hostname), $SLURM_CPUS_PER_TASK cores, $(( mem_mb / 1024 )) GB, $(date)"
python3 -u make_integrals.py --system cu_acetate --basis def2-tzvp --out cu_tzvp --guess-chk cu_svp/rohf.chk \
    --conv-tol-grad "${CONV_TOL_GRAD:-1e-5}" --max-memory $(( mem_mb * 85 / 100 )) --threads "$SLURM_CPUS_PER_TASK" \
    >> cu_tzvp/integrals.log 2>&1
status=$?
echo "finished with status $status, $(date)"
tail -5 cu_tzvp/integrals.log; cat cu_tzvp/summary.json 2>/dev/null
exit $status
