#!/bin/bash
# One-time setup on Big Red 200 for the Cr2 (32e,38o) def2-SVP M study. Run from this directory on a login node:
#
#   ./setup.sh
#
# Creates
#   $WORKDIR/svp                 integrals, orbitals, ROHF checkpoint (from inputs/), and the M<M>/PT1_M<M> outputs
#   $WORKDIR/TPSChem.jl          arnab82/TPSChem.jl, branch cepa_optimization, with its Julia packages installed
#   $WORKDIR/venv                Python with pyscf (includes mcpdft) and this pycmf checkout (pip install -e)
# and links ../svp to $WORKDIR/svp, so that queue_svp.sh finds its inputs.
#
# Settings (environment): WORKDIR (default /N/slate/$USER/cr2_svp), JULIA_MODULE (default julia),
# PYTHON_MODULE (default python).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../.." && pwd)
WORKDIR=${WORKDIR:-/N/slate/$USER/cr2_svp}
mkdir -p "$WORKDIR/svp"

# inputs: the exact integrals of results_svp/ (ooCMF |g| 6.5e-5, E = -3344.2845173020)
(cd "$here/inputs" && sha256sum -c SHA256SUMS)
for f in cmf_32e38o.npz orbitals.npz rohf.chk; do
    [ -f "$WORKDIR/svp/$f" ] || cp "$here/inputs/$f" "$WORKDIR/svp/"
done
if [ ! -e "$here/../svp" ]; then
    ln -s "$WORKDIR/svp" "$here/../svp"
elif [ "$(readlink -f "$here/../svp")" != "$(readlink -f "$WORKDIR/svp")" ]; then
    echo "../svp exists and is not $WORKDIR/svp: move it away or set WORKDIR to it" >&2; exit 1
fi

module load "${JULIA_MODULE:-julia}" "${PYTHON_MODULE:-python}"
julia --version
python3 --version

# Julia: TPSChem.jl and its packages
if [ ! -d "$WORKDIR/TPSChem.jl" ]; then
    git clone -b cepa_optimization https://github.com/arnab82/TPSChem.jl "$WORKDIR/TPSChem.jl"
fi
julia --project="$WORKDIR/TPSChem.jl" -e 'using Pkg; Pkg.instantiate(); Pkg.precompile(); using TPSChem, NPZ, JLD2'

# Python: pyscf (mcpdft is part of pyscf >= 2.15) and pycmf
if [ ! -d "$WORKDIR/venv" ]; then
    python3 -m venv "$WORKDIR/venv"
fi
"$WORKDIR/venv/bin/pip" install -q --upgrade pip
"$WORKDIR/venv/bin/pip" install -q "pyscf>=2.15" numpy scipy
"$WORKDIR/venv/bin/pip" install -q -e "$repo"
"$WORKDIR/venv/bin/python" -c 'import pyscf, pyscf.mcpdft, pycmf.pdft; print("pyscf", pyscf.__version__, "ok")'

echo "setup done: WORKDIR=$WORKDIR"
