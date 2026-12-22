"""SOMF spin-orbit integrals and orbital angular momentum in the active cMF orbitals of cmf_32e38o.npz (the orbital
order of the TPSCI states).

    python3 somf_cmf.py ../svp [--mode amfi] [--out ../svp/somf_cmf.npz]

Density for the mean field: doubly occupied orbitals + the cMF active 1RDM (rdm1a + rdm1b of the npz). AMFI
(one-centre two-electron part) is the default: the full p1vxp1 tensor of 665 AOs does not fit in memory.
L is taken about the Cr-Cr midpoint (the g tensor of the pair multiplets; gauge origin effects are small for
metal-centred SOMOs). Output: hso (3, n, n) complex Hartree (couples to s_k), L (3, n, n) complex.
"""
import argparse, os, sys
import numpy as np
from pyscf import gto

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "..", "..", ".."))
from pycmf import soc

p = argparse.ArgumentParser()
p.add_argument("dir")
p.add_argument("--mode", default="amfi", choices=["amfi", "full", "1e"])
p.add_argument("--npz", default="cmf_32e38o.npz", help="active-space file in dir (cmf_25e28o.npz for Cr-Ga)")
p.add_argument("--out", default=None)
a = p.parse_args()

orb = np.load(os.path.join(a.dir, "orbitals.npz"))
d = np.load(os.path.join(a.dir, a.npz))
geometry = str(orb["geometry"])
if not os.path.isfile(geometry):
    geometry = os.path.join(here, "..", "..", "data", os.path.basename(geometry))
mol = gto.M(atom=geometry, basis=str(orb["basis"]), charge=3, spin=int(orb["spin"]) if "spin" in orb.files else 6, verbose=0)
ncore, nact = int(d["ncore"]), int(d["nact"])
C = d["mo_coeff"]
Cdoc, Cact = C[:, :ncore], C[:, ncore:ncore + nact]
dm = 2 * Cdoc @ Cdoc.T + Cact @ (d["rdm1a"] + d["rdm1b"]) @ Cact.T
print(f"{mol.nao} AOs, {ncore} doubly occupied, {nact} active; Tr(dm S) = {np.trace(dm @ mol.intor('int1e_ovlp')):.6f}")
hso_ao = soc.somf_ao(mol, None, one_electron_only=True) if a.mode == "1e" else soc.somf_ao(mol, dm, mode=a.mode)
hso = soc.to_mo(hso_ao, Cact)
cr = [i for i in range(mol.natm) if mol.atom_symbol(i) == "Cr"]
origin = mol.atom_coords()[cr].mean(axis=0)
L = soc.to_mo(soc.angmom_ao(mol, origin), Cact)
out = a.out or os.path.join(a.dir, f"somf_cmf_{a.mode}.npz")
np.savez(out, hso=hso, L=L, origin=origin, mode=a.mode)
ci = d["cluster_index"]
blk = [np.abs(hso[:, ci == k][:, :, ci == k]).max() * soc.HARTREE2CM for k in range(1, ci.max() + 1)]
print("max |h_SO| within each cluster (cm-1):", np.round(blk, 1).tolist())
print("wrote", out)
