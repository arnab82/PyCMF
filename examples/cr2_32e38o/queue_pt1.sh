#!/bin/bash
# PT1-cMF and PT1-cMF-PDFT at one or more M, on their own (the PT1 part of queue_svp.sh): psi0 = the spin-coupled
# cMF reference states, psi1 with the cMF H0 in the first-order interacting space (TPSPT1_THRESH_FOI, default 1e-5).
# Reuses cluster_bases.jld2 of a TPSCI run at the same M when one exists (BASES_FROM, default svp/M<M>), else builds
# the cluster states itself. Outputs in $OUT/PT1_M<M> (default svp). Steps are skipped when their output exists.
#
#   TPSCHEM=/path/to/TPSChem.jl ./queue_pt1.sh "10 25 50 75 100"
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"
: "${TPSCHEM:?set TPSCHEM to the TPSChem.jl directory}"
Ms=${1:-"10 25 50 75 100"}
D=${DIR:-svp}
OUT=${OUT:-$D}
jl() { JULIA_PKG_SERVER="" julia --heap-size-hint=${HEAP:-11G} --project="$TPSCHEM" -t ${THREADS:-4} "$@"; }
for M in $Ms; do
    p=$OUT/PT1_M$M
    mkdir -p "$p"
    bases=${BASES_FROM:-$D}/M$M/cluster_bases.jld2
    if ! [ -f "$p/rdms_pt1.npz" ]; then
        echo "=== M = $M PT1-cMF (thresh_foi ${TPSPT1_THRESH_FOI:-1e-5}), $(date)"
        TPSPT1_M=$M TPSPT1_BASES="$bases" jl tps_pt1_m.jl "${NPZ:-$D/cmf_32e38o.npz}" "$p" >> "$p/pt1.log" 2>&1
    fi
    if [ -f "$p/rdms_pt1.npz" ] && ! [ -f "$p/rdms_pt1_pdft.json" ]; then
        echo "=== M = $M PT1-cMF-PDFT, $(date)"
        python3 -u tpsci_pdft.py "$D" "$p/rdms_pt1.npz" --max-memory ${PDFT_MEM:-12000} >> "$p/pdft.log" 2>&1
    fi
done
echo "=== PT1 queue done $(date)"
