#!/bin/bash
# One-time setup for the Cr2 (32e,38o) def2-SVP M study, on Big Red 200 (login node) or a local computer (Linux or
# macOS; there run_local.sh runs one M without Slurm). Run from this directory:
#
#   ./setup.sh
#
# Creates
#   $WORKDIR/svp                 integrals, orbitals, ROHF checkpoint (from inputs/), and the M<M>/PT1_M<M> outputs
#   $WORKDIR/TPSChem.jl          arnab82/TPSChem.jl, branch cepa_optimization, with its Julia packages installed
#   $WORKDIR/venv                Python with pyscf (includes mcpdft) and this pycmf checkout (pip install -e)
# and links ../svp to $WORKDIR/svp, so that queue_svp.sh finds its inputs.
#
# Settings (environment): WORKDIR (default /N/scratch/$USER/cr2_svp on Big Red, else $HOME/cr2_svp), PYTHON (python3;
# a version with pyscf wheels, 3.10-3.12, e.g. PYTHON=python3.12), and on Big Red JULIA_MODULE, PYTHON_MODULE (julia,
# python). Locally julia must be on the PATH (e.g. from juliaup: curl -fsSL https://install.julialang.org | sh).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../.." && pwd)
if [ -d /N/scratch ]; then WORKDIR=${WORKDIR:-/N/scratch/$USER/cr2_svp}; else WORKDIR=${WORKDIR:-$HOME/cr2_svp}; fi
PYTHON=${PYTHON:-python3}
mkdir -p "$WORKDIR/svp"

# inputs: the exact integrals of results_svp/ (ooCMF |g| 6.5e-5, E = -3344.2845173020)
if command -v sha256sum >/dev/null; then (cd "$here/inputs" && sha256sum -c SHA256SUMS)
else (cd "$here/inputs" && shasum -a 256 -c SHA256SUMS); fi
for f in cmf_32e38o.npz orbitals.npz rohf.chk; do
    [ -f "$WORKDIR/svp/$f" ] || cp "$here/inputs/$f" "$WORKDIR/svp/"
done
if [ ! -e "$here/../svp" ]; then
    ln -s "$WORKDIR/svp" "$here/../svp"
elif [ "$(readlink -f "$here/../svp")" != "$(readlink -f "$WORKDIR/svp")" ]; then
    echo "../svp exists and is not $WORKDIR/svp: move it away or set WORKDIR to it" >&2; exit 1
fi

if command -v module >/dev/null 2>&1; then module load "${JULIA_MODULE:-julia}" "${PYTHON_MODULE:-python}"; fi
julia --version
"$PYTHON" --version

# Julia: TPSChem.jl and its packages
if [ ! -d "$WORKDIR/TPSChem.jl" ]; then
    git clone -b cepa_optimization https://github.com/arnab82/TPSChem.jl "$WORKDIR/TPSChem.jl"
fi
julia --project="$WORKDIR/TPSChem.jl" -e 'using Pkg; Pkg.instantiate(); Pkg.precompile(); using TPSChem, NPZ, JLD2'

# Python: pyscf (mcpdft is part of pyscf >= 2.15) and pycmf
if [ ! -d "$WORKDIR/venv" ]; then
    "$PYTHON" -m venv "$WORKDIR/venv"
fi
"$WORKDIR/venv/bin/pip" install -q --upgrade pip
"$WORKDIR/venv/bin/pip" install -q --only-binary=pyscf "pyscf>=2.15" numpy scipy   # wheel only: no compiler needed
"$WORKDIR/venv/bin/pip" install -q -e "$repo"
"$WORKDIR/venv/bin/python" -c 'import pyscf, pyscf.mcpdft, pycmf.pdft; print("pyscf", pyscf.__version__, "ok")'

echo "setup done: WORKDIR=$WORKDIR"
