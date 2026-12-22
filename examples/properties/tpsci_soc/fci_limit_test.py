#!/usr/bin/env python
"""FCI-limit test of the TPSCI SI-SOC (phase 4 of examples/cr2_32e38o/PROPERTY_PLAN.md).

Model: O2 stretched to R (default 2.0 A), cc-pVDZ, one cluster per O 2p shell (3 orbitals, 4 electrons), cMF with the
antiparallel reference (3,1)(1,3) (M_S = 0, as the Cr2 problem): the 3P x 3P manifold gives S = 0, 1, 2 states.
With complete cluster bases and the full Fock space, TPSCI = CASCI(8e, 6o), so the SI-SOC from the TPSCI densities
(tpsci_soc_densities.jl + pycmf.soc.si_soc_from_densities) must equal pycmf.soc.si_soc over explicit CASCI
M_S components, state by state, to ~1e-8 cm-1 (the Davidson convergence).

    TPSCHEM=/path/to/TPSChem.jl python fci_limit_test.py [--r 2.0] [--nroots 12]
"""
import argparse, os, subprocess, sys
import numpy as np
from pyscf import gto, scf

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "..", "..", ".."))
import pycmf
from pycmf import soc

p = argparse.ArgumentParser()
p.add_argument("--r", type=float, default=2.0)
p.add_argument("--nroots", type=int, default=12)
p.add_argument("--cation", action="store_true", help="O2+ (7 active electrons, M_S = 1/2: doublets and quartets)")
p.add_argument("--work", default=None)
a = p.parse_args()
a.work = a.work or os.path.join(here, "fci_limit_cation" if a.cation else "fci_limit")
os.makedirs(a.work, exist_ok=True)
CM = soc.HARTREE2CM

# ------------------------------------------------------------------ model and integrals
mol = gto.M(atom=f"O 0 0 0; O 0 0 {a.r}", basis="cc-pvdz", charge=1 if a.cation else 0, spin=3 if a.cation else 4,
            verbose=0)
mf = scf.ROHF(mol).run(conv_tol=1e-10)
cmf = pycmf.CMF(mf)
cmf.set_clusters_from_ao([["0 O 2p"], ["1 O 2p"]], [(3, 1), (1, 2)] if a.cation else [(3, 1), (1, 3)], guess="ao")
cmf.verbose = 0
cmf.algorithm = "newton"
cmf.kernel()
ints = os.path.join(a.work, "ints.npz")
cmf.export_fermicg(ints)
d = np.load(ints)
norb, ncore = int(d["nact"]), int(d["ncore"])
Cact = d["mo_coeff"][:, ncore:ncore + norb]
hso = soc.to_mo(soc.somf_ao(mol, mf.make_rdm1().sum(0), mode="full"), Cact)
L = soc.to_mo(soc.angmom_ao(mol, origin=(0, 0, a.r / 2 / 0.52917721092)), Cact)
print(f"O2 R = {a.r} A: cMF E = {float(d['e_cmf']):.10f}, active ({int(d['fspace'].sum())}e, {norb}o), "
      f"clusters {np.bincount(d['cluster_index'])[1:]}")

# ------------------------------------------------------------------ TPSCI (full space) densities
dens = os.path.join(a.work, "dens.npz")
tps = os.environ["TPSCHEM"]
subprocess.run(["julia", f"--project={tps}", os.path.join(here, "tpsci_soc_densities.jl"), ints, "full",
                str(a.nroots), dens], check=True, env=dict(os.environ, JULIA_PKG_SERVER=""))
t = np.load(dens)
s2 = t["s2"]
spins = np.round((-1 + np.sqrt(1 + 4 * np.maximum(s2, 0))) / 2 * 2) / 2
assert np.allclose(s2, spins * (spins + 1), atol=1e-6), s2
assert np.allclose(t["splus_norm2"][t["x_scale"] > 0], 1, atol=1e-8), t["splus_norm2"]
R, dev = soc.reduced_spin_densities(list(spins), t["tz"], t["x"])
print(f"TPSCI roots: S = {spins.tolist()}; |S+psi|^2/S(S+1) - 1 max {abs(t['splus_norm2'][t['x_scale'] > 0] - 1).max():.1e}; "
      f"Tz vs X route of R: {dev:.1e}")
res_t = soc.si_soc_from_densities(list(spins), t["e"], t["dsf"], R, hso, norb, extra_ops={"L": ("space", L)})

# ------------------------------------------------------------------ CASCI reference, same states
h1, h2, h0 = d["h1"], d["h2"], float(d["h0"])
states = []
for S in sorted(set(spins)):
    n = int((spins == S).sum())
    states += soc.spin_states(h1, h2, norb, int(d["fspace"].sum()), int(2 * S), n, ecore=h0)
states.sort(key=lambda st: st.e)
e_ci = np.array([st.e for st in states])
order = np.argsort(t["e"], kind="stable")
print("spin-free energies, TPSCI - CASCI (cm-1):", np.round((np.sort(t["e"]) - e_ci) * CM, 6).tolist())
assert np.allclose(np.sort(t["e"]), e_ci, atol=1e-8)
res_c = soc.si_soc(states, hso, norb, extra_ops={"L": ("space", L)})
de = (res_t["e"] - res_c["e"]) * CM
print(f"SO energies (cm-1 above the lowest): {np.round((res_c['e'] - res_c['e'][0]) * CM, 4).tolist()}")
print(f"max |E_SO(TPSCI) - E_SO(CASCI)| = {abs(de).max():.2e} cm-1 over {len(de)} SO states")

# the lowest quintet / triplet: Heff, D (cm-1), g
for S in ((1.5,) if a.cation else (2.0, 1.0)):
    for res, tag in ((res_t, "TPSCI"), (res_c, "CASCI")):
        sp = [st.s2x / 2 for st in states] if tag == "CASCI" else list(spins)
        es = [st.e for st in states] if tag == "CASCI" else list(t["e"])
        i0 = min((i for i, s in enumerate(sp) if s == S), key=lambda i: es[i])
        Heff, Ct, idx, q = soc.effective_hamiltonian(res, i0, int(2 * S + 1))
        D, Dax, E, _, rms = soc.fit_dtensor(Heff * CM, S)
        g = soc.gtensor_principal(soc.fit_gtensor(res, Ct, idx, S))
        print(f"  S = {S:g} ({tag}): D = {Dax:+.6f} cm-1, E = {E:.6f}, g = {np.round(g, 6).tolist()}, "
              f"projection {q:.6f}, fit rms {rms:.1e}")
ok = abs(de).max() < 1e-4   # cm-1 (5e-10 Eh): Davidson convergence of degenerate roots, observed 4e-8 to 4e-6
print("FCI-limit test", "PASSED" if ok else "FAILED")
sys.exit(0 if ok else 1)
