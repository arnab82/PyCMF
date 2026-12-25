#!/bin/bash
# Cu acetate with tighter TPSCI thresholds: 1e-3, 8e-4, 6e-4, 4e-4, 2e-4, 1e-4 with a fixed thresh_foi = 1e-6
# (TPSCI_FOIS), 2 roots (S = 0, 1), PT2 and TPSCI-PDFT (12 functionals) at every threshold, plus PT1-cMF-PDFT, per M.
#
#   ACCOUNT=r01859 ./submit_cu_tzvp.sh                  # def2-TZVP, M = 25 50: integrals job first, the rest wait for it
#   BASIS=svp ACCOUNT=r01859 ./submit_cu_tzvp.sh 25 50  # same tighter scan in def2-SVP (integrals exist), for the basis effect
#   STEPS=scan ACCOUNT=r01859 ./submit_cu_tzvp.sh 50    # only the TPSCI scan
#
# Outputs: $WORKDIR/cu_tzvp (or cu_svp)/scan_foi1e-6/M<M>, PT1_M<M>. Check with ~/status.sh cu_tzvp (or cu).
# Resources at most 200G / 96 cores; resubmitting a job continues from its checkpoints.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
: "${ACCOUNT:?set ACCOUNT to your Big Red allocation (sbatch -A)}"
Ms=${*:-"25 50"}
STEPS=${STEPS:-"scan pt1"}
BASIS=${BASIS:-tzvp}
WORKDIR=${WORKDIR:-/N/scratch/$USER/cr2_svp}
D=cu_$BASIS
FOIS=${TPSCI_FOIS:-1e-6}
THR=${TPSCI_THRESHS:-1e-3,8e-4,6e-4,4e-4,2e-4,1e-4}

#                  mem  cores  time
scan_25=(  96G  48  2-00:00:00)
scan_50=( 200G  96  2-00:00:00)
pt1_25=(   64G  32  1-00:00:00)
pt1_50=(  160G  64  2-00:00:00)

cd "$here"
[ -d "$WORKDIR/venv" ] || { echo "run setup.sh first" >&2; exit 1; }
mkdir -p "$WORKDIR/$D"
[ -e "../$D" ] || ln -s "$WORKDIR/$D" "../$D"
dep=()
if [ ! -f "$WORKDIR/$D/cmf_66e68o.npz" ]; then
    [ "$BASIS" = tzvp ] || { echo "$WORKDIR/$D/cmf_66e68o.npz missing: run submit_cu.sh first" >&2; exit 1; }
    [ -f "$WORKDIR/cu_svp/rohf.chk" ] || { echo "$WORKDIR/cu_svp/rohf.chk missing (the SVP ROHF is the guess)" >&2; exit 1; }
    echo "submit Cu def2-TZVP integrals: mem 200G, 96 cores, time 2 days"
    jid=$(sbatch --parsable -A "$ACCOUNT" -J cu_tzvp_integrals --mem=200G -c 96 -t 2-00:00:00 cu_tzvp_integrals.sbatch)
    echo "  job $jid"; dep=(--dependency=afterok:$jid)
fi
for M in $Ms; do
    for S in $STEPS; do
        v="${S}_$M[@]"; r=(${!v:-200G 96 2-00:00:00})
        echo "submit Cu $BASIS $S M=$M: mem ${r[0]}, ${r[1]} cores, time ${r[2]}, 2 roots, thresholds $THR, thresh_foi $FOIS"
        sbatch -A "$ACCOUNT" -J "cu${BASIS}_${S}_M$M" --mem="${r[0]}" -c "${r[1]}" -t "${r[2]}" "${dep[@]}" \
            --export=ALL,M="$M",STEP="$S",DIR="$D",NPZ="$D/cmf_66e68o.npz",NROOTS=2,TPSCI_FOIS="$FOIS",TPSCI_THRESHS="$THR" \
            scan.sbatch
    done
done
