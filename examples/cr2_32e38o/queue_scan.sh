#!/bin/bash
# Threshold scan of the def2-SVP Cr2 problem at one or more M: TPSCI 1e-3 -> 8e-4 -> 6e-4 -> 4e-4 with
# thresh_foi = thresh / TPSCI_FOIS_RATIO (default 100), PT2 after every threshold, and TPSCI-PDFT (12 functionals) on
# the RDMs of every threshold. Outputs in $OUT/M<M> (default svp/scan_f<ratio>), apart from the svp/M<M> runs
# (thresh_foi = thresh / 10). With TPSCI_FOIS set (e.g. 1e-6), thresh_foi is that fixed value for every threshold and
# M, and the default output is svp/scan_foi<value>. Every step is skipped when its output exists, so a rerun continues.
#
#   TPSCHEM=/path/to/TPSChem.jl ./queue_scan.sh "10 25"
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"
: "${TPSCHEM:?set TPSCHEM to the TPSChem.jl directory}"
Ms=${1:-"10 25 50 75 100"}
D=${DIR:-svp}
export TPSCI_FOIS_RATIO=${TPSCI_FOIS_RATIO:-100}
export TPSCI_FOIS=${TPSCI_FOIS:-}
if [ -n "$TPSCI_FOIS" ]; then foi_desc="$TPSCI_FOIS (fixed)"; OUT=${OUT:-$D/scan_foi${TPSCI_FOIS}}
else foi_desc="thresh / $TPSCI_FOIS_RATIO"; OUT=${OUT:-$D/scan_f${TPSCI_FOIS_RATIO}}; fi
# with a fixed thresh_foi the schedule goes on to 2e-4 and 1e-4: the (O2)2 test showed TPSCI-PDFT J can sit on a
# plateau several cm-1 off through 1e-3..4e-4 while TPSCI J is converged
[ -n "${TPSCI_FOIS:-}" ] && def_thr=1e-3,8e-4,6e-4,4e-4,2e-4,1e-4 || def_thr=1e-3,8e-4,6e-4,4e-4
export TPSCI_THRESHS=${TPSCI_THRESHS:-$def_thr} TPSCI_PT2=1 TPSCI_PT2_LAST=0 TPSCI_RDMS=all
export TPSCI_MAX_MEM_CI=${TPSCI_MAX_MEM_CI:-4}
nthr=$(echo "$TPSCI_THRESHS" | tr ',' '\n' | wc -l)
jl() { JULIA_PKG_SERVER="" julia --heap-size-hint=${HEAP:-11G} --project="$TPSCHEM" -t ${THREADS:-4} "$@"; }
pdft() {   # pdft <rdm file>
    [ -f "${1%.npz}_pdft.json" ] && return 0
    python3 -u tpsci_pdft.py "$D" "$1" --max-memory ${PDFT_MEM:-12000} >> "$(dirname "$1")/pdft.log" 2>&1
}
for M in $Ms; do
    d=$OUT/M$M
    mkdir -p "$d"
    last=$(printf "%s/rdms_t%02d.npz" "$d" $((nthr - 1)))
    if ! [ -f "$d/.done" ] || ! [ -f "$last" ]; then   # tpsci_m.jl skips the thresholds it has saved, so a longer
                                                      # schedule continues from the last saved threshold
        echo "=== M = $M TPSCI, thresholds $TPSCI_THRESHS, thresh_foi = $foi_desc, PT2 at each, $(date)"
        TPSCI_M=$M jl tpsci_m.jl "${NPZ:-$D/cmf_32e38o.npz}" "$d" >> "$d/tpsci.log" 2>&1 && touch "$d/.done"
    fi
    for k in $(seq 0 $((nthr - 1))); do
        f=$(printf "%s/rdms_t%02d.npz" "$d" "$k")
        [ -f "$f" ] && { echo "=== M = $M PDFT $(basename "$f"), $(date)"; pdft "$f"; }
    done
done
echo "=== scan queue done $(date)"
