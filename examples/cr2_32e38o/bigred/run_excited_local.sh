#!/bin/bash
# Excited-state TPSCI + SI-SOC of the Cr2 properties study on a local computer (the 32 GB Mac), after ./setup.sh:
#   1. tpsci_excited.jl: M = 25 per M_s sector, all spins with full M (TPSCI_M_HI = 25), 24 roots (ground ladder +
#      the 20 2E/2T1 x 4A2 pair states), threshold 1e-3. In the 15 GB cloud container this ran out of memory in
#      compute_cluster_ops; M = 25 with M_HI = 3 fit in 11 GB but halves J (the O-bridge triplets carry the exchange).
#   2. somf_cmf.py: SOMF (AMFI) and L in the 38 cMF orbitals (seconds)
#   3. tpsci_soc_densities.jl: S+ psi and the transition 1RDMs (M = 10, 24 roots: ~1 h on 4 threads)
#   4. tpsci_si_soc.py: SI-SOC, D and g of the S = 1, 2, 3 multiplets (TPSCI energies on the diagonal)
# Every step is skipped when its output exists, so a stopped run continues (TPSCI from its saved cluster bases).
#
#   caffeinate -i ./run_excited_local.sh > run_excited.log 2>&1 &      # macOS: keeps the Mac awake
#   M=25 M_HI=25 NROOTS=24 THRESHS=1e-3 ./run_excited_local.sh           # the defaults
#   MEM_GB=26 THREADS=8 ./run_excited_local.sh                           # override memory / threads
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
if [ -d /N/scratch ]; then WORKDIR=${WORKDIR:-/N/scratch/$USER/cr2_svp}; else WORKDIR=${WORKDIR:-$HOME/cr2_svp}; fi
[ -e "$here/../svp/cmf_32e38o.npz" ] || { echo "run setup.sh first" >&2; exit 1; }
source "$WORKDIR/venv/bin/activate"

M=${M:-25}; M_HI=${M_HI:-$M}; NROOTS=${NROOTS:-24}; THRESHS=${THRESHS:-1e-3}
if [ "$(uname)" = Darwin ]; then
    ram_gb=$(( $(sysctl -n hw.memsize) / 1073741824 )); ncpu=$(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || sysctl -n hw.physicalcpu)
else
    ram_gb=$(( $(awk '/MemTotal/ {print $2}' /proc/meminfo) / 1048576 )); ncpu=$(nproc)
fi
mem_gb=${MEM_GB:-$(( ram_gb * 3 / 4 ))}
THREADS=${THREADS:-$ncpu}
HEAP=$(( mem_gb * 85 / 100 ))G
export OMP_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS VECLIB_MAXIMUM_THREADS=$THREADS
export JULIA_PKG_OFFLINE=true
TPSCHEM=$WORKDIR/TPSChem.jl
jl() { julia --heap-size-hint=$HEAP --project="$TPSCHEM" -t "$THREADS" "$@"; }

cd "$here/.."
d=svp/EXC_M${M}_HI${M_HI}_R${NROOTS}
mkdir -p "$d"
last=$(printf "t%02d" $(( $(echo "$THRESHS" | tr ',' '\n' | wc -l) - 1 )))
echo "excited TPSCI M = $M, M_HI = $M_HI, $NROOTS roots, thresholds $THRESHS on $(hostname): $THREADS threads," \
     "${mem_gb} GB of ${ram_gb}, heap $HEAP, $(date)"
echo "progress: tail -f $(pwd)/$d/tpsci.log"

if [ ! -f "$d/tpsci_$last.jld2" ]; then
    TPSCI_M=$M TPSCI_M_HI=$M_HI TPSCI_NROOTS=$NROOTS TPSCI_THRESHS=$THRESHS TPSCI_MAX_MEM_CI=${TPSCI_MAX_MEM_CI:-$(( mem_gb / 3 ))} \
        jl tpsci_excited.jl svp/cmf_32e38o.npz "$d" >> "$d/tpsci.log" 2>&1 || { echo "TPSCI failed, see $d/tpsci.log"; exit 1; }
fi
cat "$d/summary.txt"

[ -f svp/somf_cmf_amfi.npz ] || python3 properties/somf_cmf.py svp || exit 1

if [ ! -f "$d/soc_dens_$last.npz" ]; then
    echo "SOC densities, $(date)"
    jl ../properties/tpsci_soc/tpsci_soc_densities.jl svp/cmf_32e38o.npz "$d/tpsci_$last.jld2" "$d/soc_dens_$last.npz" \
        >> "$d/soc_dens.log" 2>&1 || { echo "densities failed, see $d/soc_dens.log"; exit 1; }
fi
# S^2 between the roots (spin-mixed near-degenerate pair states are rotated into spin eigenstates by tpsci_si_soc.py);
# densities written by the first version of tpsci_soc_densities.jl lack it
s2opt=""
if ! python3 -c "import numpy as np, sys; sys.exit(0 if 's2mat' in np.load('$d/soc_dens_$last.npz').files else 1)"; then
    [ -f "$d/s2mat_$last.npz" ] || jl ../properties/tpsci_soc/tpsci_s2_matrix.jl svp/cmf_32e38o.npz "$d/tpsci_$last.jld2" \
        "$d/s2mat_$last.npz" >> "$d/soc_dens.log" 2>&1 || { echo "S^2 matrix failed, see $d/soc_dens.log"; exit 1; }
    s2opt="--s2mat $d/s2mat_$last.npz"
fi
p3=$(python3 -c "
import numpy as np; d=np.load('svp/cmf_32e38o.npz'); ci=d['cluster_index']; o=np.diag(d['rdm1a']+d['rdm1b'])
print(','.join(str(i) for i in np.where((ci<=2)&(o>1.9))[0]))")
python3 properties/tpsci_si_soc.py "$d/soc_dens_$last.npz" svp/somf_cmf_amfi.npz $s2opt --out "$d/si_soc_$last.json" | tee "$d/si_soc.txt"
python3 properties/tpsci_si_soc.py "$d/soc_dens_$last.npz" svp/somf_cmf_amfi.npz $s2opt --drop-3p --p3-orbitals "$p3" \
    --out "$d/si_soc_no3p_$last.json" | tee "$d/si_soc_no3p.txt"
echo "done $(date); send back: $d/summary.txt $d/tpsci.log $d/soc_dens.log $d/si_soc*.txt $d/si_soc*.json"
