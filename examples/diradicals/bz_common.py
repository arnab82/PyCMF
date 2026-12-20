"""Starting active orbitals shared by diradical_gap.py and bz_cluster.py"""
import numpy as np
from pyscf.mcscf import avas


def active_guess(mft, ncas):
    """starting orbitals: AVAS C 2pz (the pi system); for the benzynes (pi + 2 sigma radical orbitals) the triplet
    ROHF orbitals themselves: the in-plane doubly occupied ones as the core, then the 3 occupied pi, the 2 singly
    occupied (sigma radical) and the 3 lowest virtual pi orbitals as the active space"""
    npi, _, mo = avas.avas(mft, ['C 2pz'], canonicalize=False, verbose=0)
    if npi == ncas:
        return mo
    mol, S, C = mft.mol, mft.get_ovlp(), mft.mo_coeff
    pz = [i for i, l in enumerate(mol.ao_labels()) if 'pz' in l]
    zpar = lambda i: float(C[pz, i] @ (S @ C[:, i])[pz])
    nd = int(np.sum(mft.mo_occ == 2))
    core = [i for i in range(nd) if zpar(i) < 0.5]
    pi_occ = [i for i in range(nd) if zpar(i) >= 0.5]
    somo = [nd, nd + 1]
    pi_vir = [i for i in range(nd + 2, mol.nao) if zpar(i) >= 0.5][:3]
    assert len(pi_occ) == 3 and all(zpar(i) < 0.5 for i in somo), (pi_occ, [zpar(i) for i in somo])
    act = pi_occ + somo + pi_vir
    assert len(act) == ncas and 2 * len(core) + 8 == mol.nelectron
    rest = [i for i in range(mol.nao) if i not in core + act]
    return C[:, core + act + rest]
