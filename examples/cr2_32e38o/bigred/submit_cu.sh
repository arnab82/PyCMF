#!/bin/bash
# Cu acetate (66e,68o)/def2-SVP on Big Red 200, same form as the Cr2 scan (submit_scan.sh): for each M, one TPSCI job
# (thresholds 1e-3, 8e-4, 6e-4, 4e-4, thresh_foi = thresh / 100, 2 roots S = 0, 1, PT2 and TPSCI-PDFT at every
# threshold) and one PT1-cMF + PT1-cMF-PDFT job. The first time, it also submits the integrals job (cu_integrals.sbatch)
# and makes the others wait for it. Needs setup.sh (Julia, TPSChem.jl, venv) done once.
#
#   ACCOUNT=r01859 ./submit_cu.sh                  # M = 10 25 50, both kinds
#   STEPS=scan ACCOUNT=r01859 ./submit_cu.sh 25    # some of them
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
: "${ACCOUNT:?set ACCOUNT to your Big Red allocation (sbatch -A)}"
Ms=${*:-"10 25 50"}
STEPS=${STEPS:-"scan pt1"}
WORKDIR=${WORKDIR:-/N/scratch/$USER/cr2_svp}

#                  mem  cores  time      (guesses: M = 10 used ~7 GB on 4 threads, cluster states took 4.9 h there)
scan_10=(  32G  16  1-00:00:00)
scan_25=(  96G  48  2-00:00:00)
scan_50=( 200G  96  2-00:00:00)
pt1_10=(   32G  16  0-12:00:00)
pt1_25=(   64G  32  1-00:00:00)
pt1_50=(  160G  64  2-00:00:00)

cd "$here"
[ -d "$WORKDIR/venv" ] || { echo "run setup.sh first" >&2; exit 1; }
mkdir -p "$WORKDIR/cu_svp"
[ -e ../cu_svp ] || ln -s "$WORKDIR/cu_svp" ../cu_svp
dep=()
if [ ! -f "$WORKDIR/cu_svp/cmf_66e68o.npz" ]; then
    (cd inputs_cu && if command -v sha256sum >/dev/null; then sha256sum -c SHA256SUMS; else shasum -a 256 -c SHA256SUMS; fi)
    for f in rohf.chk cmf_orbitals.npy; do [ -f "$WORKDIR/cu_svp/$f" ] || cp "inputs_cu/$f" "$WORKDIR/cu_svp/"; done
    echo "submit integrals: mem 32G, 16 cores, time 6 h"
    jid=$(sbatch --parsable -A "$ACCOUNT" -J cu_integrals --mem=32G -c 16 -t 0-06:00:00 cu_integrals.sbatch)
    echo "  job $jid"; dep=(--dependency=afterok:$jid)
fi
for M in $Ms; do
    for S in $STEPS; do
        v="${S}_$M[@]"; r=(${!v:-200G 96 2-00:00:00})
        echo "submit Cu $S M=$M: mem ${r[0]}, ${r[1]} cores, time ${r[2]}, 2 roots, thresh_foi = thresh/100"
        sbatch -A "$ACCOUNT" -J "cu_${S}_M$M" --mem="${r[0]}" -c "${r[1]}" -t "${r[2]}" "${dep[@]}" \
            --export=ALL,M="$M",STEP="$S",DIR=cu_svp,NPZ=cu_svp/cmf_66e68o.npz,NROOTS=2 scan.sbatch
    done
done
