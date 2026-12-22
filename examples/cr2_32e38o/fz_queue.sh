#!/bin/bash
# frozen Cr 1s-3p ooCMF: Cr-Ga fragment, then the dimer (def2-SVP, gradient 1e-4, as the J study)
cd "$(dirname "$0")"
export OMP_NUM_THREADS=4
python3 -u make_integrals.py --fragment crga --basis def2-svp --out crga_svp_fz --threads 4 --conv-tol-grad 1e-4 \
    --freeze-cr-core >> crga_svp_fz/make_integrals.log 2>&1
python3 -u make_integrals.py --basis def2-svp --out svp_fz --threads 4 --conv-tol-grad 1e-4 --freeze-cr-core \
    >> svp_fz/make_integrals.log 2>&1
echo "fz queue done"
