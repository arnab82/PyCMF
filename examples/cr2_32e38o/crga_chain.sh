#!/bin/bash
# Single-ion D of Cr from the Cr-Ga fragment with every diagonal of the study (properties README): after
# make_integrals.py --fragment crga --out crga_svp. Steps are skipped when their output exists (resumable).
#   TPSCHEM=/path/to/TPSChem.jl ./crga_chain.sh            # M = 20 per M_s sector (8 above ref + 1/2), 18 roots, 20 seeded Cr states (all 15 ligand-field states)
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd); cd "$here"
: "${TPSCHEM:?set TPSCHEM}"
M=${M:-20}; M_HI=${M_HI:-8}; NROOTS=${NROOTS:-18}; NEXC=${NEXC:-20}   # 15 GB cloud: M = 25 runs out of memory in the cluster operators
D=crga_svp; X=$D/EXC_M${M}_R${NROOTS}; P=$D/PT1_M${M}_R${NROOTS}
jl() { TPSCHEM_OPS_BUILD_THREADS=${TPSCHEM_OPS_BUILD_THREADS:-1} JULIA_PKG_SERVER="" julia --heap-size-hint=${HEAP:-12G} --project="$TPSCHEM" -t ${THREADS:-4} "$@"; }
[ -f $D/cmf_25e28o.npz ] || { echo "integrals missing: make_integrals.py --fragment crga --out $D"; exit 1; }
mkdir -p $X $P
[ -f $X/rdms_t00.npz ] || TPSCI_M=$M TPSCI_M_HI=$M_HI TPSCI_NROOTS=$NROOTS TPSCI_NEXC=$NEXC TPSCI_PT2=1 TPSCI_RDMS=1 \
    jl tpsci_excited.jl $D/cmf_25e28o.npz $X >> $X/tpsci.log 2>&1 || { echo "TPSCI failed ($X/tpsci.log)"; exit 1; }
cat $X/summary.txt
[ -f $X/soc_dens_t00.npz ] || jl ../properties/tpsci_soc/tpsci_soc_densities.jl $D/cmf_25e28o.npz $X/tpsci_t00.jld2 \
    $X/soc_dens_t00.npz >> $X/soc_dens.log 2>&1 || { echo "densities failed"; exit 1; }
[ -f $D/somf_cmf_amfi.npz ] || python3 properties/somf_cmf.py $D --npz cmf_25e28o.npz || exit 1
[ -f $X/rdms_t00_pdft_roots.json ] || python3 -u tpsci_pdft.py $D $X/rdms_t00.npz --all-roots >> $X/pdft.log 2>&1 \
    || { echo "TPSCI-PDFT failed ($X/pdft.log)"; exit 1; }
[ -f $P/rdms_pt1.npz ] || TPSPT1_M=$M TPSPT1_NEXC=$NEXC TPSPT1_NROOTS=$NROOTS TPSPT1_BASES=$X/cluster_bases.jld2 \
    jl tps_pt1_m.jl $D/cmf_25e28o.npz $P >> $P/pt1.log 2>&1 || { echo "PT1-cMF failed ($P/pt1.log)"; exit 1; }
[ -f $P/rdms_pt1_pdft_roots.json ] || python3 -u tpsci_pdft.py $D $P/rdms_pt1.npz --all-roots >> $P/pdft.log 2>&1 \
    || { echo "PT1-cMF-PDFT failed ($P/pdft.log)"; exit 1; }
python3 - $P <<'PY'
import json, sys, numpy as np
P = sys.argv[1]; d = np.load(f"{P}/rdms_pt1.npz"); j = json.load(open(f"{P}/rdms_pt1_pdft_roots.json"))
e, e2 = d["energies"], d["e2a"]
j.update({"PT1_ref": list(map(float, e)), "PT1_ref_E2": list(map(float, e + e2)), "PT1_H": list(map(float, d["e_rdm"]))})
json.dump(j, open(f"{P}/pt1_energies.json", "w"), indent=1)
PY
extras="$P/pt1_energies.json:PT1_ref $P/pt1_energies.json:PT1_ref_E2 $P/pt1_energies.json:PT1_H"
for k in $(python3 -c "import json; print(' '.join(x for x in json.load(open('$P/pt1_energies.json')) if x.startswith('e_pdft_')))"); do
    extras="$extras $P/pt1_energies.json:$k"
done
python3 properties/crga_diagonals.py $X $extras | tee $X/diagonals.md
