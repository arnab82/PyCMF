#!/bin/bash
# One M of the Cr2 study on a local computer (after ./setup.sh), without Slurm: TPSCI to 6e-4 (PT2 at 6e-4),
# TPSCI-PDFT, PT1-cMF, PT1-cMF-PDFT, as cr2_M.sbatch does on Big Red. Stopped runs continue from the checkpoints.
#
#   ./run_local.sh 75                     # memory from the machine (75% of RAM), all cores
#   MEM_GB=24 THREADS=8 TPSCI_MAX_MEM_CI=10 ./run_local.sh 75
#
# Runs in the foreground; to keep it going after the terminal closes:
#   nohup ./run_local.sh 75 > run_M75.log 2>&1 &
# and on macOS, against sleep while it runs:
#   caffeinate -i ./run_local.sh 75 > run_M75.log 2>&1 &
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
M=${1:?usage: run_local.sh <M>}
if [ -d /N/scratch ]; then WORKDIR=${WORKDIR:-/N/scratch/$USER/cr2_svp}; else WORKDIR=${WORKDIR:-$HOME/cr2_svp}; fi
[ -e "$here/../svp/cmf_32e38o.npz" ] || { echo "run setup.sh first" >&2; exit 1; }
source "$WORKDIR/venv/bin/activate"

if [ "$(uname)" = Darwin ]; then
    ram_gb=$(( $(sysctl -n hw.memsize) / 1073741824 )); ncpu=$(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || sysctl -n hw.physicalcpu)
else
    ram_gb=$(( $(awk '/MemTotal/ {print $2}' /proc/meminfo) / 1048576 )); ncpu=$(nproc)
fi
mem_gb=${MEM_GB:-$(( ram_gb * 3 / 4 ))}
export TPSCHEM=$WORKDIR/TPSChem.jl
export THREADS=${THREADS:-$ncpu}
export HEAP=$(( mem_gb * 85 / 100 ))G
export TPSCI_MAX_MEM_CI=${TPSCI_MAX_MEM_CI:-$(( mem_gb / 4 ))}   # GB for the dense CI Hamiltonian
export PDFT_MEM=$(( mem_gb * 1024 / 2 ))
export OMP_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS VECLIB_MAXIMUM_THREADS=$THREADS
export JULIA_PKG_OFFLINE=true

cd "$here/.."
echo "M = $M on $(hostname), $THREADS threads, ${mem_gb} GB of ${ram_gb}, heap $HEAP, max_mem_ci $TPSCI_MAX_MEM_CI GB, $(date)"
echo "progress: tail -f $(pwd)/svp/M$M/tpsci.log (then svp/PT1_M$M/pt1.log)"
./queue_svp.sh "$M"
status=$?
echo "M = $M finished with status $status, $(date)"
grep -h '^t02' "svp/M$M/summary.txt" 2>/dev/null
cat "svp/PT1_M$M/summary.txt" 2>/dev/null
python3 pdft_by_functional.py svp --Ms 10 25 50 "$M" 2>/dev/null | head -20
exit $status
