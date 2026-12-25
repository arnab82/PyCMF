#!/bin/bash
# Progress and results of the Big Red runs, one block per M: what is running now (last log line), J of every finished
# threshold (TPSCI var, +PT2), the PDFT J range of every threshold, and PT1-cMF / PT1-cMF-PDFT.
#
#   ./status.sh               # Cr2 threshold scan (svp/scan_f100) and the older svp/M<M> runs
#   ./status.sh foi           # Cr2 scan with fixed thresh_foi (svp/scan_foi*)
#   ./status.sh cu            # Cu acetate def2-SVP (cu_svp/scan_*)
#   ./status.sh cu_tzvp       # Cu acetate def2-TZVP (cu_tzvp/scan_*), with the integrals job's last lines
set -u
WORKDIR=${WORKDIR:-/N/scratch/$USER/cr2_svp}
case "${1:-cr2}" in
    cu) roots=($(ls -d "$WORKDIR"/cu_svp/scan_* 2>/dev/null)) ;;
    cu_tzvp) roots=($(ls -d "$WORKDIR"/cu_tzvp/scan_* 2>/dev/null))
             echo "== cu_tzvp integrals:"; tail -3 "$WORKDIR/cu_tzvp/integrals.log" 2>/dev/null
             grep -a "iter\|gnorm\||g|" "$WORKDIR/cu_tzvp/pycmf.log" 2>/dev/null | tail -2; echo ;;
    foi) roots=($(ls -d "$WORKDIR"/svp/scan_foi* 2>/dev/null)) ;;
    *)  roots=("$WORKDIR/svp/scan_f100" "$WORKDIR/svp") ;;
esac
command -v squeue >/dev/null && squeue -u "$USER" -o "%.10i %.16j %.3t %.11M %.5C %.6m %R" && echo
# the venv python needs the python module's libpython; any python3 reads the json files
py=python3
"$WORKDIR/venv/bin/python" -c 1 2>/dev/null && py=$WORKDIR/venv/bin/python
for R in "${roots[@]}"; do
    [ -d "$R" ] || continue
    echo "################ $R"
    for d in $(ls -d "$R"/M* 2>/dev/null | sort -V); do
        echo "== $(basename "$d")"
        last=$(grep -aE "Selected CI Iteration|TPSCI Iter|2RDM|on-cluster|E2|threshold|seconds" "$d/tpsci.log" 2>/dev/null | tail -1)
        [ -f "$d/.done" ] || [ -f "$d/.pt2_done" ] && echo "   TPSCI finished" || echo "   now: ${last:-(no log yet: building cluster states)}"
        grep -h "^t[0-9]" "$d/summary.txt" 2>/dev/null | tac | awk '!seen[$1]++' | tac | awk '{printf "   %s eps %s ncfg %6s  J(var) %8s  J(+PT2) %8s\n", $1, $3, $5, $(NF-2), $NF}'
        for j in "$d"/rdms_t0*_pdft.json; do
            [ -f "$j" ] && $py - "$j" <<'PY'
import json, sys
d = json.load(open(sys.argv[1])); f = {k[7:]: v for k, v in d.items() if k.startswith("j_pdft_")}
print("   %s PDFT J: %s  (range %.2f to %.2f)" % (sys.argv[1].split("/")[-1][5:8], " ".join("%s %.2f" % kv for kv in f.items()), min(f.values()), max(f.values())))
PY
        done
    done
    for p in $(ls -d "$R"/PT1_M* 2>/dev/null | sort -V); do
        echo "== $(basename "$p")"
        if [ -f "$p/summary.txt" ]; then awk '{print "   Jref", $(NF-4), " J(ref+E2)", $(NF-2), " J(<H>)", $NF}' "$p/summary.txt"
        else echo "   now: $(grep -aE "seconds|part|root|first-order|reference" "$p/pt1.log" 2>/dev/null | tail -1)"; fi
        [ -f "$p/rdms_pt1_pdft.json" ] && $py - "$p/rdms_pt1_pdft.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1])); f = {k[7:]: v for k, v in d.items() if k.startswith("j_pdft_")}
print("   PT1-cMF-PDFT J: " + " ".join("%s %.2f" % kv for kv in f.items()))
PY
    done
done
