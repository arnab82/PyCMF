#!/bin/bash
# Excited-state TPSCI + SI-SOC of the Cr2 properties study on Big Red 200 (run_excited_local.sh under Slurm):
# tpsci_excited.jl, SOMF, S+ densities (one-body cluster operators only), S^2 matrix, SI-SOC with and without the
# Cr 3p in h_SO. Submit with submit_excited.sh (sets M, M_HI, NROOTS, THRESHS and the resources); resubmitting the
# same job continues from the checkpoints in $WORKDIR/svp/EXC_M<M>_HI<M_HI>_R<NROOTS>.
#SBATCH -J cr2_exc
#SBATCH -p general
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -o %x_%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
module load "${JULIA_MODULE:-julia}" "${PYTHON_MODULE:-python}"
export MEM_GB=$(( SLURM_MEM_PER_NODE / 1024 * 90 / 100 ))   # run_excited_local.sh: heap 85% of this, dense CI 1/3
export THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$THREADS
./run_excited_local.sh
