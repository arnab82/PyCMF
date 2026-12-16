"""SI-SOC reference code (pycmf.soc): atomic fine structure, Lande g, O2 ZFS."""
import numpy as np
import pytest
from pyscf import gto, scf, mcscf

from pycmf import soc


def _atom(sym, spin, nelecas, roots, basis="cc-pvdz"):
    mol = gto.M(atom=f"{sym} 0 0 0", basis=basis, spin=spin, verbose=0)
    mf = scf.ROHF(mol).run()
    tw, nr = roots[0]
    sa = mcscf.CASSCF(mf, 3, nelecas).state_average_([1 / nr] * nr)
    sa.fix_spin_(ss=tw / 2 * (tw / 2 + 1))
    sa.kernel()
    ci = mcscf.CASCI(mf, 3, nelecas)
    h1, ec = ci.get_h1eff(sa.mo_coeff)
    h2 = ci.get_h2eff(sa.mo_coeff)
    states = []
    for tw, nr in roots:
        states += soc.spin_states(h1, h2, 3, nelecas, tw, nr, ecore=ec)
    act = sa.mo_coeff[:, sa.ncore:sa.ncore + 3]
    hso = soc.to_mo(soc.somf_ao(mol, sa.make_rdm1(), mode="full"), act)
    L = soc.to_mo(soc.angmom_ao(mol), act)
    return soc.si_soc(states, hso, 3, extra_ops={"L": ("space", L)})


def test_carbon_fine_structure():
    r = _atom("C", 2, 2, [(2, 3), (0, 6)])
    S2 = sum(m @ m for m in r["mats"]["S"])
    assert np.allclose(np.diag(S2).real, [2] * 9 + [0] * 6, atol=1e-8)
    e = (r["e"][:9] - r["e"][0]) * soc.HARTREE2CM
    # 3P0 < 3P1 (x3) < 3P2 (x5), Lande interval rule 1:2, exp 16.4 / 43.4 cm-1
    assert np.allclose(e[1:4], e[1], atol=0.05) and np.allclose(e[4:9], e[4], atol=0.05)
    assert e[4] / e[1] == pytest.approx(3.0, rel=0.02)
    assert 10 < e[1] < 22


def test_boron_g_factor():
    r = _atom("B", 1, 1, [(1, 3)])
    _, Ct, idx, _ = soc.effective_hamiltonian(r, 0, 2, select="lowest")
    g = soc.gtensor_principal(soc.fit_gtensor(r, Ct, idx, 0.5))
    assert np.allclose(g, 0.6659, atol=2e-3)  # 2P1/2: g_J = 2/3 (with g_e)


def _o2(basis="cc-pvdz"):
    mol = gto.M(atom="O 0 0 0; O 0 0 1.2075", basis=basis, spin=2, verbose=0)
    return mol, scf.ROHF(mol).run()


def test_reduced_densities_match_ci_path():
    """si_soc_reduced (what TPSCI supplies: densities between M = S components) == the CI-vector SI-SOC."""
    mol, mf = _o2()
    sa = mcscf.CASSCF(mf, 6, 8).state_average_([1 / 3] * 3)
    sa.fix_spin_(ss=2)
    sa.kernel()
    ci = mcscf.CASCI(mf, 6, 8)
    h1, ec = ci.get_h1eff(sa.mo_coeff)
    h2 = ci.get_h2eff(sa.mo_coeff)
    st = (soc.spin_states(h1, h2, 6, 8, 2, 3, ecore=ec) + soc.spin_states(h1, h2, 6, 8, 0, 6, ecore=ec)
          + soc.spin_states(h1, h2, 6, 8, 4, 1, ecore=ec))
    act = sa.mo_coeff[:, sa.ncore:sa.ncore + 6]
    hso = soc.to_mo(soc.somf_ao(mol, sa.make_rdm1(), mode="amfi"), act)
    L = soc.to_mo(soc.angmom_ao(mol), act)
    a = soc.si_soc(st, hso, 6, extra_ops={"L": ("space", L)})
    red, sf = soc.reduced_from_states(st, 6)
    b = soc.si_soc_reduced([s.s2x for s in st], [s.e for s in st], red, sf, hso, L_mo=L)
    assert abs(a["H"] - b["H"]).max() < 1e-9
    assert abs(a["mats"]["L"] - b["mats"]["L"]).max() < 1e-6
    for r in (a, b):
        H, Ct, idx, _ = soc.effective_hamiltonian(r, 0, 3)
        D = soc.fit_dtensor(H * soc.HARTREE2CM, 1)[1]
        assert 1.5 < D < 2.5


def test_direct_somf_equals_full():
    mol, mf = _o2()
    dm = mf.make_rdm1()
    dm = dm[0] + dm[1]
    assert abs(soc.somf_ao(mol, dm, mode="direct") - soc.somf_ao(mol, dm, mode="full")).max() < 1e-12


def test_spin_spin():
    """Single determinant = pyscf-properties zfs.uhf.direct_spin_spin (1.5059 cm-1 here); Wigner-Eckart M = 0 / M = 1."""
    from pyscf.fci import cistring
    mol, mf = _o2()
    C = mf.mo_coeff[:, 4:10]
    ci = np.zeros((cistring.num_strings(6, 5), cistring.num_strings(6, 3)))
    ci[cistring.str2addr(6, 5, 0b011111), cistring.str2addr(6, 3, 0b000111)] = 1
    g = soc.ssc_integrals(mol, C)
    D = soc.dtensor_ssc(g, soc.spin_2rdm(ci, 6, (5, 3)), 1)
    assert soc.daxial(D)[0] * soc.HARTREE2CM == pytest.approx(1.5059, abs=2e-4)
    mc = mcscf.CASSCF(mf, 6, 8)
    mc.fix_spin_(ss=2)
    mc.kernel()
    g = soc.ssc_integrals(mol, mc.mo_coeff[:, 4:10])
    c0, ne0 = soc.lower(mc.ci, 6, (5, 3))
    o1 = np.einsum("xypqrs,pqrs->xy", g, soc.spin_2rdm(mc.ci, 6, (5, 3)))
    o0 = np.einsum("xypqrs,pqrs->xy", g, soc.spin_2rdm(c0 / np.linalg.norm(c0), 6, ne0))
    t = lambda o: o - np.trace(o) / 3 * np.eye(3)
    assert t(o0)[2, 2] / t(o1)[2, 2] == pytest.approx(-2.0, abs=1e-5)
