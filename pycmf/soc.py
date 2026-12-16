"""Spin-orbit coupling by state interaction (SI-SOC) for small active spaces.

A reference implementation, independent of the system: it is the check for the cluster (TPSCI) SOC code and the
engine for monomer / small-dimer benchmarks (ZFS, g tensors, fine structure).

Pieces
------
- ``somf_ao``: spin-orbit mean-field (SOMF) operator in the AO basis, Breit-Pauli one-electron term plus the
  mean-field two-electron term (spin-own + spin-other orbit) of a spin-averaged density, full or one-centre
  ("amfi", one-centre two-electron integrals only: the only affordable choice for > ~150 AOs).
- ``angmom_ao``: orbital angular momentum L = r x p about an origin (for g tensors).
- ``spin_states``: CASCI/FCI states of given S in the M_S = S sector, all M_S components by S- (Condon-Shortley).
- ``si_soc``: the spin-orbit matrix over all M_S components, spin-free energies on the diagonal (any method:
  CASSCF, NEVPT2, TPSCI, PDFT ... can be substituted), diagonalized.
- ``effective_hamiltonian``: des Cloizeaux projection of SO states on a model space.
- ``fit_dtensor`` / ``fit_gtensor``: S.D.S and mu_B (L + g_e S) -> S.g.B from effective Hamiltonians.

Convention: H_SO = sum_pq sum_k h^k_pq [a+_p a_q]^{s_k} with s = sigma/2, h^k = i (alpha^2/2)(I^k + V2e^k), Hermitian.
Spin-orbit energies in Hartree unless the function says cm-1.
"""
from __future__ import annotations

import numpy as np
from pyscf import fci, lib
from pyscf.data import nist
from pyscf.fci import addons

HARTREE2CM = nist.HARTREE2WAVENUMBER
ALPHA2 = nist.ALPHA ** 2
G_E = nist.G_ELECTRON  # 2.00231930...


# ----------------------------------------------------------------------------------------------- integrals
def _jk_p1vxp1(eri, dm):
    vj = np.einsum('yijkl,lk->yij', eri, dm)
    vk = np.einsum('yijkl,jk->yil', eri, dm) + np.einsum('yijkl,li->ykj', eri, dm)
    return vj, vk


def somf_ao(mol, dm, mode="amfi", one_electron_only=False):
    """SOMF operator h[k] (3, nao, nao), complex Hermitian, Hartree, coupling to s_k.

    dm: spin-summed AO density (core + state-averaged active).  mode: "full" or "amfi" (one-centre 2e).
    """
    h1 = mol.intor_asymmetric('int1e_pnucxp', 3)
    v2 = np.zeros_like(h1)
    if not one_electron_only:
        if mode == "full":
            eri = mol.intor('int2e_p1vxp1', 3).reshape((3,) + (mol.nao,) * 4)
            vj, vk = _jk_p1vxp1(eri, dm)
            v2 = vj - 1.5 * vk
        elif mode == "amfi":
            ao_loc = mol.ao_loc_nr()
            for ia, (sh0, sh1, p0, p1) in enumerate(mol.aoslice_by_atom()):
                if p1 == p0:
                    continue
                n = p1 - p0
                eri = mol.intor('int2e_p1vxp1', 3, shls_slice=(sh0, sh1) * 4).reshape(3, n, n, n, n)
                vj, vk = _jk_p1vxp1(eri, dm[p0:p1, p0:p1])
                v2[:, p0:p1, p0:p1] = vj - 1.5 * vk
        else:
            raise ValueError(mode)
    return 1j * (ALPHA2 / 2) * (h1 + v2)


def angmom_ao(mol, origin=(0.0, 0.0, 0.0)):
    """L_k = (r - origin) x p in the AO basis (3, nao, nao), complex Hermitian (purely imaginary)."""
    with mol.with_common_origin(origin):
        rxdel = mol.intor('int1e_cg_irxp', 3)  # real antisymmetric matrix of (r x nabla)
    return -1j * rxdel


def to_mo(h_ao, mo):
    return np.einsum('pi,kpq,qj->kij', mo.conj(), h_ao, mo)


# ----------------------------------------------------------------------------------------------- states
class SpinState:
    """One spin-free state: energy, S, and its CI vector for every M_S (dict M2 -> (vec, (na, nb)))."""

    def __init__(self, e, s2x, vecs, label=""):
        self.e, self.s2x, self.vecs, self.label = e, s2x, vecs, label  # s2x = 2S


def lower(ci, norb, nelec):
    """S- |ci> = sum_p a+_pb a_pa |ci>; returns (vector, new nelec)."""
    na, nb = nelec
    out = 0
    for p in range(norb):
        t = addons.des_a(ci, norb, (na, nb), p)
        out = out + addons.cre_b(t, norb, (na - 1, nb), p)
    return out, (na - 1, nb + 1)


def spin_states(h1, h2, norb, nelec_total, twos, nroots, ecore=0.0, label="", **kw):
    """Spin-free CASCI states of spin S = twos/2, all M_S components (normalized, Condon-Shortley phases)."""
    na = (nelec_total + twos) // 2
    nb = nelec_total - na
    solver = fci.direct_spin1.FCI()
    solver = fci.addons.fix_spin_(solver, ss=0.5 * twos * (0.5 * twos + 1), shift=kw.pop("shift", 0.5))
    solver.conv_tol = kw.pop("conv_tol", 1e-11)
    solver.max_cycle = 300
    for k, v in kw.items():
        setattr(solver, k, v)
    es, cis = solver.kernel(h1, h2, norb, (na, nb), nroots=nroots, ecore=ecore)
    if nroots == 1:
        es, cis = [es], [cis]
    out = []
    for r, (e, c) in enumerate(zip(es, cis)):
        vecs = {twos: (c / np.linalg.norm(c), (na, nb))}
        cur, ne = c, (na, nb)
        for m2 in range(twos - 2, -twos - 1, -2):
            cur, ne = lower(cur, norb, ne)
            cur = cur / np.linalg.norm(cur)
            vecs[m2] = (cur, ne)
        out.append(SpinState(e, twos, vecs, f"{label}S={twos/2:g}#{r}"))
    return out


def _des_all(vec, norb, nelec):
    na, nb = nelec
    da = np.array([addons.des_a(vec, norb, nelec, p).ravel() for p in range(norb)]) if na > 0 else None
    db = np.array([addons.des_b(vec, norb, nelec, p).ravel() for p in range(norb)]) if nb > 0 else None
    return da, db


def _trans(da_b, db_b, da_k, db_k, ne_b, ne_k):
    """<bra| a+_{p s} a_{q s'} |ket> = <a_{p s} bra | a_{q s'} ket>, for the four spin blocks, when sectors match."""
    out = {}
    na_b, nb_b = ne_b
    na_k, nb_k = ne_k
    if (na_b, nb_b) == (na_k, nb_k):
        norb = (da_b if da_b is not None else db_b).shape[0]
        z = np.zeros((norb, norb))
        out['aa'] = da_b.conj() @ da_k.T if da_b is not None else z
        out['bb'] = db_b.conj() @ db_k.T if db_b is not None else z
    elif (na_b, nb_b) == (na_k + 1, nb_k - 1):  # a+_a a_b
        out['ab'] = da_b.conj() @ db_k.T
    elif (na_b, nb_b) == (na_k - 1, nb_k + 1):  # a+_b a_a
        out['ba'] = db_b.conj() @ da_k.T
    return out


def expand(states, norb):
    """Flatten states to the list of (state index, M2, vec, nelec) with annihilated vectors cached."""
    basis = []
    for i, st in enumerate(states):
        for m2 in sorted(st.vecs, reverse=True):
            vec, ne = st.vecs[m2]
            basis.append((i, m2, ne, _des_all(vec, norb, ne)))
    return basis


def one_body_spin_matrices(basis, ops, norb):
    """Matrices of sum_pq O^k_pq [a+_p a_q]^{s_k} (spin-vector operator, e.g. H_SO) and of S_k, L_k-like spatial
    operators, over the expanded basis.

    ops: dict name -> (kind, mats(3, norb, norb)); kind "spin" (couples to s_k) or "space" (spin-free, k = x,y,z).
    Returns dict name -> (3, n, n) complex, plus 'S' -> (3, n, n).
    """
    n = len(basis)
    res = {name: np.zeros((3, n, n), complex) for name in ops}
    res['S'] = np.zeros((3, n, n), complex)
    eye = np.eye(norb)
    for I, (_, _, neI, (daI, dbI)) in enumerate(basis):
        for J, (_, _, neJ, (daJ, dbJ)) in enumerate(basis):
            t = _trans(daI, dbI, daJ, dbJ, neI, neJ)
            if not t:
                continue
            for name, (kind, h) in list(ops.items()) + [('S', ('spin', np.array([eye, eye, eye])))]:
                hx, hy, hz = h
                v = np.zeros(3, complex)
                if kind == "spin":
                    if 'aa' in t:
                        aa, bb = t['aa'], t['bb']
                        v[2] = 0.5 * (np.einsum('pq,pq', hz, aa) - np.einsum('pq,pq', hz, bb))
                    if 'ab' in t:  # 1/2 (h^x - i h^y) a+_a a_b
                        v[0] = 0.5 * np.einsum('pq,pq', hx, t['ab'])
                        v[1] = -0.5j * np.einsum('pq,pq', hy, t['ab'])
                    if 'ba' in t:  # 1/2 (h^x + i h^y) a+_b a_a
                        v[0] = 0.5 * np.einsum('pq,pq', hx, t['ba'])
                        v[1] = 0.5j * np.einsum('pq,pq', hy, t['ba'])
                else:
                    if 'aa' in t:
                        v = np.array([np.einsum('pq,pq', h[k], t['aa'] + t['bb']) for k in range(3)])
                res[name][:, I, J] = v
    return res


# ----------------------------------------------------------------------------------------------- SI-SOC
def si_soc(states, h_so_mo, norb, energies=None, extra_ops=None):
    """Diagonalize H_SF + H_SO over all M_S components of `states`.

    energies: spin-free energies to put on the diagonal (default: the CASCI energies of `states`); substitute
    NEVPT2 / TPSCI / PDFT energies here.  h_so_mo: (3, norb, norb) SOMF in the active MOs.
    extra_ops: dict name -> (kind, mats) e.g. {'L': ('space', L_mo)} for g tensors.
    Returns dict with eigenvalues e (Hartree), eigenvectors c, and the operator matrices in the spin-free basis.
    """
    basis = expand(states, norb)
    ops = {'SO': ('spin', h_so_mo)}
    if extra_ops:
        ops.update(extra_ops)
    mats = one_body_spin_matrices(basis, ops, norb)
    eSF = np.array([st.e for st in states]) if energies is None else np.asarray(energies)
    H = np.diag([eSF[i] for i, _, _, _ in basis]).astype(complex) + mats['SO'].sum(axis=0)
    assert np.allclose(H, H.conj().T, atol=1e-10), "H_SO not Hermitian"
    e, c = np.linalg.eigh(H)
    return dict(e=e, c=c, H=H, mats=mats, basis=[(i, m2) for i, m2, _, _ in basis], states=states)


def effective_hamiltonian(res, model_state, nso, select="weight"):
    """des Cloizeaux effective Hamiltonian of the `nso` SO states (largest model weight) on the |S, M> of spin-free `model_state`.

    Returns Heff (model basis ordered M = S..-S), the transformed SO vectors, and the projection norm (quality).
    """
    idx = [k for k, (i, _) in enumerate(res['basis']) if i == model_state]
    # SO states with the largest weight on the model space (the model multiplet need not be the lowest)
    wgt = (abs(res['c'][idx, :]) ** 2).sum(axis=0)
    # "lowest" for orbitally degenerate terms (e.g. atoms), where one spatial component is not the model
    sel = np.arange(nso) if select == "lowest" else np.sort(np.argsort(-wgt)[:nso])
    res['selected'] = sel
    C = res['c'][idx][:, sel]  # model x SO
    w = np.linalg.svd(C, compute_uv=False)
    ovl = C @ C.conj().T
    s, u = np.linalg.eigh(ovl)
    Ct = u @ np.diag(s ** -0.5) @ u.conj().T @ C
    Heff = Ct @ np.diag(res['e'][sel]) @ Ct.conj().T
    return Heff, Ct, idx, w.min() ** 2


def spin_matrices(S):
    m = np.arange(S, -S - 1, -1)
    sz = np.diag(m)
    sp = np.zeros((len(m), len(m)))
    for k in range(1, len(m)):
        sp[k - 1, k] = np.sqrt(S * (S + 1) - m[k] * (m[k] + 1))
    sx = 0.5 * (sp + sp.T)
    sy = -0.5j * (sp - sp.T)
    return np.array([sx, sy, sz], dtype=complex)


def fit_dtensor(Heff, S):
    """Fit Heff = S.D.S + c (D symmetric traceless). Returns D (3x3, same units as Heff), D_ax, E, rms."""
    Sm = spin_matrices(S)
    n = Sm.shape[1]
    basis, keys = [np.eye(n)], []
    for a in range(3):
        for b in range(a, 3):
            basis.append(0.5 * (Sm[a] @ Sm[b] + Sm[b] @ Sm[a]) * (1 if a == b else 2))
            keys.append((a, b))
    A = np.array([b.ravel() for b in basis]).T
    x, *_ = np.linalg.lstsq(np.vstack([A.real, A.imag]), np.concatenate([Heff.ravel().real, Heff.ravel().imag]),
                            rcond=None)
    D = np.zeros((3, 3))
    for (a, b), v in zip(keys, x[1:]):
        D[a, b] = D[b, a] = v
    D -= np.trace(D) / 3 * np.eye(3)
    resid = Heff - sum(xi * bi for xi, bi in zip(x, basis))
    d, vec = np.linalg.eigh(D)
    order = np.argsort(abs(d))  # |Dzz| largest, |Dxx| <= |Dyy| convention
    dx, dy, dz = d[order]
    Dax = 1.5 * dz
    E = 0.5 * (dx - dy)
    if Dax and abs(E / Dax) > 1 / 3:
        pass  # caller may reorient; reported as is
    return D, Dax, abs(E), vec[:, order], np.sqrt(np.mean(abs(resid) ** 2))


def fit_gtensor(res, Ct, idx, S, L_key='L'):
    """g tensor of the model spin S: projected mu_k / mu_B = L_k + g_e S_k  ==  sum_l g_lk S~_l (effective spin)."""
    c = res['c'][:, res['selected']]
    Sm = spin_matrices(S)
    g = np.zeros((3, 3))
    for k in range(3):
        Mk = res['mats'][L_key][k] + G_E * res['mats']['S'][k]
        Mso = c.conj().T @ Mk @ c          # SO basis
        Meff = Ct @ Mso @ Ct.conj().T       # model basis
        A = np.array([s.ravel() for s in Sm]).T
        x, *_ = np.linalg.lstsq(np.vstack([A.real, A.imag]),
                                np.concatenate([Meff.ravel().real, Meff.ravel().imag]), rcond=None)
        g[:, k] = x
    return g


def gtensor_principal(g):
    return np.sqrt(np.linalg.eigvalsh(g @ g.T))
