#!/bin/bash
# The def2-SVP M study of results_svp/: TPSCI (to the 6e-4 threshold, PT2 at 6e-4 only), PT1-cMF in the same cluster states,
# and PDFT on the 6e-4 TPSCI RDMs and the PT1-cMF RDMs, for each M. Every step is skipped when its output exists, so
# after an interruption the same command continues where it stopped.
#
#   TPSCHEM=/path/to/TPSChem.jl ./queue_svp.sh "10 25 50 75"
#   DIR=tzvp TPSCHEM=... ./queue_svp.sh "25 50"      # another integral directory of make_integrals.py (default svp)
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"
: "${TPSCHEM:?set TPSCHEM to the TPSChem.jl directory}"
Ms=${1:-"10 25 50 75"}
D=${DIR:-svp}
jl() { JULIA_PKG_SERVER="" julia --heap-size-hint=${HEAP:-11G} --project="$TPSCHEM" -t ${THREADS:-4} "$@"; }
export TPSCI_THRESHS=1e-3,8e-4,6e-4 TPSCI_MAX_MEM_CI=${TPSCI_MAX_MEM_CI:-4} TPSCI_PT2=1 TPSCI_PT2_LAST=1   # PT2 at 6e-4 only
pdft() {   # pdft <rdm file>
    [ -f "${1%.npz}_pdft.json" ] && return 0
    python3 -u tpsci_pdft.py "$D" "$1" --max-memory ${PDFT_MEM:-12000} >> "$(dirname "$1")/pdft.log" 2>&1
}
for M in $Ms; do
    d=$D/M$M
    mkdir -p "$d"
    if ! [ -f "$d/.pt2_done" ]; then   # tpsci_m.jl itself skips the thresholds it has saved
        echo "=== M = $M TPSCI"
        TPSCI_M=$M jl tpsci_m.jl "$D/cmf_32e38o.npz" "$d" >> "$d/tpsci.log" 2>&1 && touch "$d/.pt2_done"
    fi
    [ -f "$d/rdms_t02.npz" ] && pdft "$d/rdms_t02.npz"
    p=$D/PT1_M$M
    if ! [ -f "$p/rdms_pt1.npz" ]; then
        echo "=== M = $M PT1-cMF"
        mkdir -p "$p"
        TPSPT1_M=$M TPSPT1_BASES="$d/cluster_bases.jld2" jl tps_pt1_m.jl "$D/cmf_32e38o.npz" "$p" >> "$p/pt1.log" 2>&1
    fi
    [ -f "$p/rdms_pt1.npz" ] && pdft "$p/rdms_pt1.npz"
done
echo "=== queue done"
