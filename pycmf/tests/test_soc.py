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
