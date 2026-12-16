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


def _densities_from_states(states, norb):
    """Dsf, Tz, X of soc.reduced_spin_densities from the M0 and M0 + 1 components of CASCI states."""
    m2_0 = min(m2 for m2 in states[0].vecs if m2 >= 0)
    n = len(states)
    Dsf = np.zeros((n, n, norb, norb)); Tz = np.zeros_like(Dsf); X = np.zeros_like(Dsf)
    low = [soc._des_all(st.vecs[m2_0][0], norb, st.vecs[m2_0][1]) + (st.vecs[m2_0][1],) for st in states]
    for I, st in enumerate(states):
        for J in range(n):
            t = soc._trans(low[I][0], low[I][1], low[J][0], low[J][1], low[I][2], low[J][2])
            Dsf[I, J] = t['aa'] + t['bb']
            Tz[I, J] = t['aa'] - t['bb']
            if m2_0 + 2 in st.vecs:
                vec, ne = st.vecs[m2_0 + 2]
                da, db = soc._des_all(vec, norb, ne)
                X[I, J] = soc._trans(da, db, low[J][0], low[J][1], ne, low[J][2])['ab']
    return Dsf, Tz, X


@pytest.mark.parametrize("sym,spin,nel,roots", [("C", 2, 2, [(2, 3), (0, 6)]), ("N", 3, 3, [(3, 1), (1, 8)])])
def test_wigner_eckart_assembly(sym, spin, nel, roots):
    """SI-SOC from one M_S component per state (Wigner-Eckart) == SI-SOC over explicit components."""
    mol = gto.M(atom=f"{sym} 0 0 0", basis="cc-pvdz", spin=spin, verbose=0)
    mf = scf.ROHF(mol).run()
    ci = mcscf.CASCI(mf, 3, nel)
    h1, ec = ci.get_h1eff()
    h2 = ci.get_h2eff()
    states = []
    for tw, nr in roots:
        states += soc.spin_states(h1, h2, 3, nel, tw, nr, ecore=ec)
    act = mf.mo_coeff[:, ci.ncore:ci.ncore + 3]
    hso = soc.to_mo(soc.somf_ao(mol, mf.make_rdm1().sum(0), mode="full"), act)
    L = soc.to_mo(soc.angmom_ao(mol), act)
    ref = soc.si_soc(states, hso, 3, extra_ops={"L": ("space", L)})
    Dsf, Tz, X = _densities_from_states(states, 3)
    spins = [st.s2x / 2 for st in states]
    R, dev = soc.reduced_spin_densities(spins, Tz, X)
    assert dev < 1e-8
    res = soc.si_soc_from_densities(spins, [st.e for st in states], Dsf, R, hso, 3, extra_ops={"L": ("space", L)})
    assert res['basis'] == ref['basis']
    assert np.allclose(res['e'], ref['e'], atol=1e-10)
    for k in ('SO', 'L', 'S'):
        assert np.allclose(res['mats'][k], ref['mats'][k], atol=1e-9), k


@pytest.mark.parametrize("atom,ncas,nel,R", [("H", 2, 2, 4.0), ("Li", 4, 6, 10.0)])
def test_ssc_point_dipole_limit(atom, ncas, nel, R):
    """First-order SSC D of a triplet of two distant atoms = point dipoles, D = -3/2 (g^2 alpha^2 / 4) / R^3
    (Li: the 1s pairs are active, so the alpha-beta part of the spin density must cancel them)."""
    from pyscf import fci
    mol = gto.M(atom=f"{atom} 0 0 0; {atom} 0 0 {R}", basis="cc-pvdz", spin=2, verbose=0)
    mf = scf.ROHF(mol).run()
    mc = mcscf.CASCI(mf, ncas, nel)
    mc.ncore = 0
    h1, ec = mc.get_h1eff()
    h2 = mc.get_h2eff()
    vec, ne = soc.spin_states(h1, h2, ncas, nel, 2, 1, ecore=ec)[0].vecs[2]
    _, (aa, ab, bb) = fci.direct_spin1.make_rdm12s(vec, ncas, ne)
    D = soc.ssc_dtensor(soc.ssc_integrals(mol, mf.mo_coeff[:, :ncas]), aa, ab, bb, 1.0)
    Dax, E, axes = soc.dtensor_parameters(D)
    ref = -1.5 * soc.G_E ** 2 * soc.ALPHA2 / 4 / (R / 0.52917721092) ** 3
    assert Dax == pytest.approx(ref, rel=2e-3)
    assert E == pytest.approx(0, abs=1e-12)
    assert abs(axes[2, 2]) == pytest.approx(1, abs=1e-8)


def _o2(basis="cc-pvdz"):
    mol = gto.M(atom="O 0 0 0; O 0 0 1.2075", basis=basis, spin=2, verbose=0)
    return mol, scf.ROHF(mol).run()


def test_direct_somf_equals_full():
    mol, mf = _o2()
    dm = mf.make_rdm1()
    dm = dm[0] + dm[1]
    assert abs(soc.somf_ao(mol, dm, mode="direct") - soc.somf_ao(mol, dm, mode="full")).max() < 1e-12


def test_ssc_reference_and_spin_flip_terms():
    """ROHF determinant of O2 with doubly occupied active orbitals (tests the spin-flip 2-RDM terms):
    pyscf-properties zfs.uhf.direct_spin_spin gives 1.5059 cm-1 with g = 2; ssc_dtensor uses g_e^2/4.
    Correlated state: Wigner-Eckart, M = 0 / M = 1 ratio of the rank-2 expectation value = -2."""
    from pyscf.fci import cistring, direct_spin1
    mol, mf = _o2()
    C = mf.mo_coeff[:, 4:10]
    ci = np.zeros((cistring.num_strings(6, 5), cistring.num_strings(6, 3)))
    ci[cistring.str2addr(6, 5, 0b011111), cistring.str2addr(6, 3, 0b000111)] = 1
    f = soc.ssc_integrals(mol, C)
    _, (aa, ab, bb) = direct_spin1.make_rdm12s(ci, 6, (5, 3))
    D = soc.ssc_dtensor(f, aa, ab, bb, 1)
    assert soc.dtensor_parameters(D)[0] * soc.HARTREE2CM == pytest.approx(1.5059 * soc.G_E ** 2 / 4, abs=3e-4)
    mc = mcscf.CASSCF(mf, 6, 8)
    mc.fix_spin_(ss=2)
    mc.kernel()
    f = soc.ssc_integrals(mol, mc.mo_coeff[:, 4:10])
    c0, ne0 = soc.lower(mc.ci, 6, (5, 3))
    d1 = soc.ssc_dtensor(f, *direct_spin1.make_rdm12s(mc.ci, 6, (5, 3))[1], 1)
    _, (aa, ab, bb) = direct_spin1.make_rdm12s(c0 / np.linalg.norm(c0), 6, ne0)
    d0 = soc.ssc_dtensor(f, aa, ab, bb, 1)   # same formula on M = 0: rank-2 value scales by (3M^2 - S(S+1)) / S(2S-1)
    assert d0[2, 2] / d1[2, 2] == pytest.approx(-2.0, abs=1e-5)
