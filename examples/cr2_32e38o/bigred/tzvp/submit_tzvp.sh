#!/bin/bash
# def2-TZVP pipeline on Big Red 200, step by step (after ../setup.sh, which made $WORKDIR, TPSChem.jl and the venv):
#
#   ACCOUNT=r00000 ./submit_tzvp.sh 1              # step 1: ROHF + ooCMF + integrals (one big job)
#   ACCOUNT=r00000 ./submit_tzvp.sh 2 "25 50"      # step 2: for each M, TPSCI (6e-4, PT2 at 6e-4), TPSCI-PDFT,
#                                                   #         PT1-cMF, PT1-cMF-PDFT (needs step 1's cmf_32e38o.npz)
#   ACCOUNT=r00000 ./submit_tzvp.sh all "25 50"    # step 1, then step 2 starting when step 1 succeeds
#   ./submit_tzvp.sh 3                             # step 3 (login node): the J table per functional over M
#
# A job stopped by its time limit is resubmitted with the same command: every step continues from its checkpoints.
# Resources: edit below after the first job (sacct -j <id> -o JobID,MaxRSS,Elapsed).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
step=${1:?usage: submit_tzvp.sh 1|2|all|3 ["M values"]}
Ms=${2:-"25 50"}
WORKDIR=${WORKDIR:-/N/scratch/$USER/cr2_svp}
top=$(cd "$here/../.." && pwd)            # examples/cr2_32e38o

#                 mem   cores  time
res_ints=(        240G  128   2-00:00:00)
res_tpsci_25=(     48G   16   2-00:00:00)
res_tpsci_50=(     96G   32   2-00:00:00)
res_tpsci_other=( 240G  128   2-00:00:00)

[ -e "$top/svp/rohf.chk" ] || { echo "run ../setup.sh first (it puts the def2-SVP ROHF in $WORKDIR/svp)" >&2; exit 1; }
mkdir -p "$WORKDIR/tzvp"
if [ ! -e "$top/tzvp" ]; then ln -s "$WORKDIR/tzvp" "$top/tzvp"; fi

submit_ints() {
    : "${ACCOUNT:?set ACCOUNT to your Big Red allocation}"
    (cd "$here" && sbatch --parsable -A "$ACCOUNT" --mem="${res_ints[0]}" -c "${res_ints[1]}" -t "${res_ints[2]}" \
        --export=ALL step1_integrals.sbatch)
}
submit_m() {   # submit_m <dependency or empty>
    : "${ACCOUNT:?set ACCOUNT to your Big Red allocation}"
    local dep=${1:-}
    for M in $Ms; do
        v="res_tpsci_$M[@]"; r=(${!v:-${res_tpsci_other[@]}})
        (cd "$here/.." && sbatch -A "$ACCOUNT" -J "cr2_tzvp_M$M" --mem="${r[0]}" -c "${r[1]}" -t "${r[2]}" \
            ${dep:+--dependency=afterok:$dep} --export=ALL,M="$M",DIR=tzvp cr2_M.sbatch)
    done
}

case $step in
    1)   id=$(submit_ints); echo "step 1: job $id (log $WORKDIR/tzvp/integrals.log)" ;;
    2)   [ -e "$top/tzvp/cmf_32e38o.npz" ] || { echo "step 1 has not written tzvp/cmf_32e38o.npz yet" >&2; exit 1; }
         submit_m "" ;;
    all) id=$(submit_ints); echo "step 1: job $id"; submit_m "$id" ;;
    3)   source "$WORKDIR/venv/bin/activate"
         cd "$top" && python3 pdft_by_functional.py tzvp --Ms $Ms --out tzvp/pdft_by_functional.md ;;
    *)   echo "step must be 1, 2, all or 3" >&2; exit 1 ;;
esac
