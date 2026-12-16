#!/usr/bin/env python
"""Reference SI-SOC for any molecule: SA-CASSCF -> SOMF -> spin-orbit states -> ZFS (D, E) and g of a multiplet.

The CASSCF reference that the cluster (TPSCI) SOC is checked against, and the single-ion numbers for pairs
(replace one metal of a dimer by a diamagnetic ion with --replace).

Example, Cr(III) single ion (S = 3/2: 10 quartets 4A2/4T2/4T1 + 15 doublets 2E/2T1/2T2 of d3):
    python soc_casscf.py --xyz cr.xyz --charge 0 --twos 3 --ncas 5 --nelecas 3 \
        --roots 3:10,1:15 --avas "Cr 3d" --basis def2-tzvp --out cr_soc.json
Pair with one metal replaced (atom 0 -> Ga; then charge/spin are those of the new species):
    python soc_casscf.py --xyz cr2.xyz --replace 0:Ga --charge 3 --twos 3 ...

--roots: 2S:nroots,...   the first entry is the ground multiplet whose ZFS / g are reported.
State averaging is over all roots listed (equal weights per spin block, --sa-spin to average only the first).
"""
import argparse, json, sys, os
import numpy as np
from pyscf import gto, scf, mcscf, lib
from pyscf.mcscf import addons as mcaddons
from pyscf.fci import addons as fciaddons

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from pycmf import soc


def build_mol(a):
    atoms = gto.format_atom(a.xyz if not os.path.isfile(a.xyz) else open(a.xyz).read().split("\n", 2)[2]
                            if open(a.xyz).read().split("\n", 1)[0].strip().isdigit() else open(a.xyz).read(),
                            unit="Angstrom")
    if a.replace:
        for item in a.replace.split(","):
            i, el = item.split(":")
            atoms[int(i)] = (el, atoms[int(i)][1])
    return gto.M(atom=atoms, unit="Bohr", basis=a.basis, charge=a.charge, spin=a.twos, verbose=a.verbose,
                 max_memory=a.mem)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--xyz", required=True, help="xyz file (or pyscf atom string)")
    p.add_argument("--replace", default="", help="i:El,... replace atoms (0-based), e.g. a metal by Ga/Zn")
    p.add_argument("--charge", type=int, default=0)
    p.add_argument("--twos", type=int, required=True, help="2S of the ground multiplet (ROHF spin)")
    p.add_argument("--basis", default="def2-svp")
    p.add_argument("--x2c", action="store_true", help="scalar X2C (use a relativistic-contracted basis)")
    p.add_argument("--newton", default="auto", choices=["auto", "yes", "no"],
                   help="second-order ROHF (auto: beyond 400 AOs; slow with DF for ~700 AOs, use no)")
    p.add_argument("--df", default="", help="density fitting of ROHF and CASSCF with this auxiliary basis "
                                            "(e.g. def2-universal-jkfit); needed beyond ~300 AOs")
    p.add_argument("--ncas", type=int, required=True)
    p.add_argument("--nelecas", type=int, required=True)
    p.add_argument("--avas", default="", help="AVAS labels, e.g. 'Cr 3d' (else ROHF orbitals around the HOMO)")
    p.add_argument("--avas-threshold", type=float, default=0.2, help="AVAS threshold (0.5 keeps M-L bonding pairs out)")
    p.add_argument("--roots", required=True, help="2S:n,... e.g. 3:10,1:15")
    p.add_argument("--casci", action="store_true", help="no orbital optimization: CASCI on the (AVAS) orbitals, "
                                                        "SOMF with the ROHF density (large molecules)")
    p.add_argument("--sa-spin", action="store_true", help="state-average the first spin block only")
    p.add_argument("--somf", default="amfi", choices=["amfi", "full", "1e"])
    p.add_argument("--origin", default="metal", help="gauge origin for L: 'metal' (first transition metal), "
                                                     "'charge' or x,y,z in Angstrom")
    p.add_argument("--ssc", default="", help="first-order spin-spin D of the ground multiplet with the AOs of these "
                                         "atoms (0-based, comma separated; 'metal+N' = first metal and its N nearest)")
    p.add_argument("--energies", default="", help="json {label: E_h} to replace the CASSCF diagonal (NEVPT2...)")
    p.add_argument("--mem", type=int, default=8000)
    p.add_argument("--verbose", type=int, default=4)
    p.add_argument("--out", default="soc.json")
    a = p.parse_args()

    mol = build_mol(a)
    roots = [tuple(int(x) for x in r.split(":")) for r in a.roots.split(",")]
    mf = scf.ROHF(mol)
    if a.x2c:
        mf = mf.x2c()
    if a.df:
        mf = mf.density_fit(auxbasis=a.df)   # CASSCF / CASCI of a DF mean field use the same fitting
    if a.newton == "yes" or (a.newton == "auto" and mol.nao > 400):
        mf = mf.newton()
    else:
        mf.level_shift, mf.max_cycle, mf.conv_tol = 0.2, 200, 1e-9
    mf.chkfile = os.path.splitext(a.out)[0] + "_rohf.chk"
    if os.path.exists(mf.chkfile):   # restart from (or reuse) a converged ROHF
        mf.kernel(mf.from_chk(mf.chkfile))
    else:
        mf.kernel()

    mc = mcscf.CASSCF(mf, a.ncas, a.nelecas)
    mo = mf.mo_coeff
    if a.avas:
        from pyscf.mcscf import avas
        ncas, nel, mo = avas.avas(mf, a.avas.split(","), canonicalize=True, threshold=a.avas_threshold)
        assert ncas == a.ncas and nel == a.nelecas, f"AVAS gave ({nel}e,{ncas}o)"
    solvers, weights = [], []
    blocks = roots[:1] if a.sa_spin else roots
    nst = sum(n for _, n in blocks)
    for tw, n in blocks:
        s = mc.fcisolver.__class__(mol)
        s.spin, s.nroots = tw, n
        s = fciaddons.fix_spin_(s, ss=tw / 2 * (tw / 2 + 1))
        solvers.append(s)
        weights += [1 / nst] * n
    mc = mcaddons.state_average_mix_(mc, solvers, weights)
    mc.max_cycle_macro = 200
    if not a.casci:
        mc.kernel(mo)
        mo = mc.mo_coeff
    act = mo[:, mc.ncore:mc.ncore + a.ncas]

    ci = mcscf.CASCI(mf, a.ncas, a.nelecas)
    h1, ec = ci.get_h1eff(mo)
    h2 = ci.get_h2eff(mo)
    states = []
    for tw, n in roots:
        states += soc.spin_states(h1, h2, a.ncas, a.nelecas, tw, n, ecore=ec)
    e_sf = [st.e for st in states]
    if a.energies:
        sub = json.load(open(a.energies))
        e_sf = [sub.get(st.label, st.e) for st in states]

    if a.somf == "1e":
        hso_ao = soc.somf_ao(mol, None, one_electron_only=True)
    else:
        dm = mf.make_rdm1() if a.casci else mc.make_rdm1()
        dm = dm.sum(0) if getattr(dm, "ndim", 2) == 3 else dm
        hso_ao = soc.somf_ao(mol, dm, mode=a.somf)
    if a.origin == "metal":
        tm = [i for i in range(mol.natm) if 21 <= gto.charge(mol.atom_symbol(i)) <= 30
              or 39 <= gto.charge(mol.atom_symbol(i)) <= 48]
        origin = mol.atom_coord(tm[0]) if tm else np.zeros(3)
    elif a.origin == "charge":
        z = mol.atom_charges()
        origin = z @ mol.atom_coords() / z.sum()
    else:
        origin = np.array([float(x) for x in a.origin.split(",")]) / lib.param.BOHR
    L = soc.to_mo(soc.angmom_ao(mol, origin), act)
    res = soc.si_soc(states, soc.to_mo(hso_ao, act), a.ncas, energies=e_sf, extra_ops={"L": ("space", L)})

    S = roots[0][0] / 2
    nso = roots[0][0] + 1
    Heff, Ct, idx, q = soc.effective_hamiltonian(res, 0, nso)
    out = dict(sf_cm=[(st.label, (e - e_sf[0]) * soc.HARTREE2CM) for st, e in zip(states, e_sf)],
               so_cm=list((res["e"] - res["e"][0])[:min(40, len(res["e"]))] * soc.HARTREE2CM),
               projection=q, S=S)
    if S >= 1:
        D, Dax, E, axes, rms = soc.fit_dtensor(Heff * soc.HARTREE2CM, S)
        out.update(D_tensor_cm=D.tolist(), D_cm=Dax, E_cm=E, E_over_D=E / Dax if Dax else 0,
                   D_axes=axes.tolist(), fit_rms_cm=rms)
    if S >= 0.5:
        g = soc.fit_gtensor(res, Ct, idx, S)
        out.update(g_tensor=g.tolist(), g_principal=list(soc.gtensor_principal(g)))
    if a.ssc and S >= 1:
        from pyscf import fci
        if a.ssc.startswith("metal"):
            tm = [i for i in range(mol.natm) if 21 <= gto.charge(mol.atom_symbol(i)) <= 30][0]
            nn = int(a.ssc.split("+")[1]) if "+" in a.ssc else 0
            dist = np.linalg.norm(mol.atom_coords() - mol.atom_coord(tm), axis=1)
            atoms = list(np.argsort(dist)[:nn + 1])
        else:
            atoms = [int(x) for x in a.ssc.split(",")]
        vec, ne = states[0].vecs[roots[0][0]]
        _, (aa, ab, bb) = fci.direct_spin1.make_rdm12s(vec, a.ncas, ne)
        Dss = soc.ssc_dtensor(soc.ssc_integrals(mol, act, atoms=atoms), aa, ab, bb, S) * soc.HARTREE2CM
        Dss_ax, Ess, _ = soc.dtensor_parameters(Dss)
        Dtot = np.array(out["D_tensor_cm"]) + Dss
        Dt_ax, Et, _ = soc.dtensor_parameters(Dtot)
        out.update(ssc_atoms=[int(x) for x in atoms], D_ss_tensor_cm=Dss.tolist(), D_ss_cm=Dss_ax, E_ss_cm=Ess,
                   D_total_cm=Dt_ax, E_total_cm=Et, D_total_tensor_cm=Dtot.tolist())
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k not in ("sf_cm", "so_cm", "D_tensor_cm", "g_tensor",
                                                                 "D_axes")}, indent=1))


if __name__ == "__main__":
    main()
