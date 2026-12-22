#!/bin/bash
# PT1-cMF (ligand-field model space) with 24 roots for the Cr-Ga comparison, then its PDFT and the D table
cd "$(dirname "$0")/.."
X=crga_svp/EXC_M20_R18; P=crga_svp/PT1_M20_R24; mkdir -p $P
jl() { TPSCHEM_OPS_BUILD_THREADS=1 JULIA_PKG_SERVER="" julia --heap-size-hint=10G --project=/home/user/TPSChem.jl -t ${THREADS:-2} "$@"; }
[ -f $P/rdms_pt1.npz ] || TPSPT1_RDM_PARTS=${TPSPT1_RDM_PARTS:-32} TPSPT1_M=20 TPSPT1_NEXC=30 TPSPT1_NROOTS=24 TPSPT1_BASES=$X/cluster_bases.jld2 \
    jl tps_pt1_m.jl crga_svp/cmf_25e28o.npz $P >> $P/pt1.log 2>&1 || { echo "PT1-cMF failed"; exit 1; }
[ -f $P/rdms_pt1_pdft_roots.json ] || python3 -u tpsci_pdft.py crga_svp $P/rdms_pt1.npz --all-roots >> $P/pdft.log 2>&1 || { echo "PT1-PDFT failed"; exit 1; }
python3 - $P <<'PY'
import json, sys, numpy as np
P = sys.argv[1]; d = np.load(f"{P}/rdms_pt1.npz"); j = json.load(open(f"{P}/rdms_pt1_pdft_roots.json"))
e, e2 = d["energies"], d["e2a"]
j.update({"PT1_ref": list(map(float, e)), "PT1_ref_E2": list(map(float, e + e2)), "PT1_H": list(map(float, d["e_rdm"]))})
json.dump(j, open(f"{P}/pt1_energies.json", "w"), indent=1)
PY
ex="$P/pt1_energies.json:PT1_ref $P/pt1_energies.json:PT1_ref_E2 $P/pt1_energies.json:PT1_H"
for k in $(python3 -c "import json; print(' '.join(x for x in json.load(open('$P/pt1_energies.json')) if x.startswith('e_pdft_')))"); do ex="$ex $P/pt1_energies.json:$k"; done
python3 properties/crga_diagonals.py $X $ex | tee $X/diagonals.md
echo "all done"
