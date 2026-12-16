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

    dm: spin-summed AO density (core + state-averaged active).
    mode: "full" (stored 2e integrals, small bases), "direct" (integral-direct, same result, no storage) or
    "amfi" (one-centre 2e integrals only).
    """
    h1 = mol.intor_asymmetric('int1e_pnucxp', 3)
    v2 = np.zeros_like(h1)
    if not one_electron_only:
        if mode == "full":
            eri = mol.intor('int2e_p1vxp1', 3).reshape((3,) + (mol.nao,) * 4)
            vj, vk = _jk_p1vxp1(eri, dm)
            v2 = vj - 1.5 * vk
        elif mode == "direct":  # integral-direct, nothing stored: full SOMF for large AO bases
            from pyscf.scf import jk
            vj, vk1, vk2 = jk.get_jk(mol, [dm, dm, dm], ['ijkl,lk->ij', 'ijkl,jk->il', 'ijkl,li->kj'],
                                     intor='int2e_p1vxp1', comp=3, aosym='s1')
            v2 = vj - 1.5 * (vk1 + vk2)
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


# ----------------------------------------------------------------------------------------------- reduced densities
# Entry point for wavefunctions that are not CI vectors (TPSCI): only one transition density per pair of spin-free
# states is needed, between their highest components M = S. The Wigner-Eckart theorem gives all other M.
#   Spin tensor of a+_p a_q:  T_{+1} = -a+_{pa} a_{qb}/sqrt2,  T_0 = (a+_{pa} a_{qa} - a+_{pb} a_{qb})/2,
#                             T_{-1} = a+_{pb} a_{qa}/sqrt2
#   <I S_I M_I| T_k(pq) |J S_J M_J> = <S_J M_J; 1 k | S_I M_I> R^{IJ}_{pq}      (R: reduced triplet density)
#   H_SO = sum_pq h(pq).s(pq) = sum_pq sum_k (-1)^k h_{-k}(pq) T_k(pq),
#   h_{+1} = -(h_x + i h_y)/sqrt2, h_0 = h_z, h_{-1} = (h_x - i h_y)/sqrt2.
from math import factorial, sqrt


def clebsch(j1x2, m1x2, j2x2, m2x2, jx2, mx2):
    """<j1 m1; j2 m2 | j m>, all arguments doubled (integers)."""
    if m1x2 + m2x2 != mx2 or not abs(j1x2 - j2x2) <= jx2 <= j1x2 + j2x2 or (j1x2 + j2x2 + jx2) % 2:
        return 0.0
    if abs(m1x2) > j1x2 or abs(m2x2) > j2x2 or abs(mx2) > jx2:
        return 0.0
    f = lambda x2: factorial(x2 // 2)
    pre = sqrt((jx2 + 1) * f(jx2 + j1x2 - j2x2) * f(jx2 - j1x2 + j2x2) * f(j1x2 + j2x2 - jx2)
               / f(j1x2 + j2x2 + jx2 + 2))
    pre *= sqrt(f(jx2 + mx2) * f(jx2 - mx2) * f(j1x2 - m1x2) * f(j1x2 + m1x2) * f(j2x2 - m2x2) * f(j2x2 + m2x2))
    tot = 0.0
    for k in range(0, j1x2 + j2x2 + jx2 + 2, 2):
        a = [k, j1x2 + j2x2 - jx2 - k, j1x2 - m1x2 - k, j2x2 + m2x2 - k, jx2 - j2x2 + m1x2 + k,
             jx2 - j1x2 - m2x2 + k]
        if min(a) < 0:
            continue
        tot += (-1) ** (k // 2) / np.prod([f(x) for x in a])
    return pre * tot


def reduced_density(blocks, s2_I, s2_J):
    """Reduced triplet transition density R^{IJ} from spin-block 1-RDMs between the M = S components.

    blocks: dict with any of 'aa', 'bb' (<I|a+_{p a} a_{q a}|J> ...), 'ab' (<I|a+_{p a} a_{q b}|J>), 'ba';
            bra I at M_I = S_I, ket J at M_J = S_J (s2_* = 2S).  Returns R (norb, norb) or None if it vanishes
            by symmetry.
    """
    k2 = s2_I - s2_J  # 2k
    if abs(k2) > 2 or k2 % 2:
        return None
    if k2 == 0:
        T = 0.5 * (blocks['aa'] - blocks['bb'])
    elif k2 == 2:   # k = +1: bra has one more alpha
        T = -blocks['ab'] / sqrt(2)
    else:           # k = -1
        T = blocks['ba'] / sqrt(2)
    cg = clebsch(s2_J, s2_J, 2, k2, s2_I, s2_I)
    if abs(cg) < 1e-12:
        return None   # S_I = S_J = 0
    return T / cg


def si_soc_reduced(s2, energies, red, sf, h_so_mo, L_mo=None):
    """SI-SOC from reduced densities.

    s2: 2S of each spin-free state; energies: their spin-free energies (any method);
    red: dict (I, J) -> reduced triplet density R^{IJ} (I <= J suffices; the rest by Hermiticity);
    sf:  dict (I, J) -> spin-free transition 1-RDM sum_s <I M|a+_{ps} a_{qs}|J M> for S_I = S_J (for L / g), may be {}.
    Returns the same dict as si_soc (e, c, H, mats with 'SO', 'S', 'L'), so effective_hamiltonian / fit_* apply.
    """
    basis = [(i, m2) for i, t in enumerate(s2) for m2 in range(t, -t - 1, -2)]
    pos = {b: n for n, b in enumerate(basis)}
    n = len(basis)
    hs = {+1: -(h_so_mo[0] + 1j * h_so_mo[1]) / sqrt(2), 0: h_so_mo[2], -1: (h_so_mo[0] - 1j * h_so_mo[1]) / sqrt(2)}
    HSO = np.zeros((n, n), complex)
    full = dict(red)
    for (I, J), R in red.items():
        if (J, I) not in full and R is not None:
            # R^{JI}_{pq} from Hermiticity: <J M_J|T_k(pq)|I M_I> = (-1)^k <I M_I|T_{-k}(qp)|J M_J>^*
            # -> R^{JI} = (-1)^{S_I - S_J} sqrt((2S_I+1)/(2S_J+1)) (R^{IJ})^dagger   (CG symmetry)
            ph = (-1) ** ((s2[I] - s2[J]) // 2) * sqrt((s2[I] + 1) / (s2[J] + 1))
            full[(J, I)] = ph * R.conj().T
    for (I, J), R in full.items():
        if R is None:
            continue
        for mI in range(s2[I], -s2[I] - 1, -2):
            for mJ in range(s2[J], -s2[J] - 1, -2):
                k2 = mI - mJ
                if abs(k2) > 2:
                    continue
                cg = clebsch(s2[J], mJ, 2, k2, s2[I], mI)
                if cg == 0:
                    continue
                k = k2 // 2
                HSO[pos[(I, mI)], pos[(J, mJ)]] += (-1) ** k * cg * np.einsum('pq,pq', hs[-k], R)
    S = np.zeros((3, n, n), complex)
    for i, t in enumerate(s2):
        idx = [pos[(i, m2)] for m2 in range(t, -t - 1, -2)]
        S[np.ix_([0, 1, 2], idx, idx)] = spin_matrices(t / 2)
    mats = {'SO': HSO, 'S': S}
    if L_mo is not None:
        L = np.zeros((3, n, n), complex)
        for (I, J), D in sf.items():
            for m2 in range(s2[I], -s2[I] - 1, -2):
                for k in range(3):
                    L[k, pos[(I, m2)], pos[(J, m2)]] = np.einsum('pq,pq', L_mo[k], D)
                    if (J, I) not in sf:
                        L[k, pos[(J, m2)], pos[(I, m2)]] = np.conj(L[k, pos[(I, m2)], pos[(J, m2)]])
        mats['L'] = L
    H = np.diag([energies[i] for i, _ in basis]).astype(complex) + HSO
    err = abs(H - H.conj().T).max()
    assert err < 1e-8, f"H_SO not Hermitian ({err:.1e}): check the reduced densities"
    e, c = np.linalg.eigh(H)
    return dict(e=e, c=c, H=H, mats={**mats, 'SO': HSO[None]}, basis=basis)


def reduced_from_states(states, norb):
    """Reduced and spin-free transition densities of CASCI `states` (spin_states) between their M = S components:
    what a TPSCI code has to supply to si_soc_reduced. Used for testing."""
    top = [(st.s2x, *st.vecs[st.s2x]) for st in states]
    des = [_des_all(v, norb, ne) for _, v, ne in top]
    red, sf = {}, {}
    z = np.zeros((norb, norb))
    for I in range(len(states)):
        for J in range(I, len(states)):
            (sI, _, neI), (sJ, _, neJ) = top[I], top[J]
            if abs(sI - sJ) > 2:
                continue
            t = _trans(*des[I], *des[J], neI, neJ)
            blocks = {'aa': t.get('aa', z), 'bb': t.get('bb', z), 'ab': t.get('ab', z), 'ba': t.get('ba', z)}
            red[(I, J)] = reduced_density(blocks, sI, sJ)
            if sI == sJ:
                sf[(I, J)] = blocks['aa'] + blocks['bb']
    return red, sf


# ----------------------------------------------------------------------------------------------- spin-spin (SSC)
# First-order direct spin-spin ZFS of a multiplet (McWeeny-Mizuno), from the M = S component |Psi> of the state:
#   H_SS = alpha^2 sum_{i<j} s_i.T(ij).s_j  (g = 2),   T_ab(r) = (r^2 delta_ab - 3 r_a r_b) / r^5
#   D_ab = alpha^2 / (S(2S-1)) <Psi| sum_{i<j} T_ab(ij) (3 s_iz s_jz - s_i.s_j) |Psi>
#        = alpha^2 / (S(2S-1)) * 1/2 sum_pqrs (pq|T_ab|rs) P_pqrs
#   P = 1/2 (G^aaaa + G^bbbb - G^aabb - G^bbaa) - 1/2 (G^abba + G^baab),  G^{s s' t t'}_pqrs = <a+_ps a+_rt a_st' a_qs'>
# Closed-shell core orbitals do not contribute. For one determinant this is the UHF formula of pyscf-properties
# (zfs.uhf.direct_spin_spin), which the tests compare against.


def ssc_integrals(mol, C, mode="full"):
    """(pq|T_ab|rs) over the orbitals C (nao, n): (3, 3, n, n, n, n).  T_ab from d/dr1_a d/dr2_b (1/r12).

    mode "full": all AO integrals (ao2mo, int2e_ip1ip2);  "onecentre": only integrals with all four AOs on one atom
    (the single-ion spin-spin part; add inter-site dipolar coupling in the spin model).
    """
    n = C.shape[1]
    if mode == "full":
        from pyscf import ao2mo
        g = ao2mo.general(mol, (C, C, C, C), intor='int2e_ip1ip2', comp=9, aosym='s1', compact=False)
        g = np.asarray(g).reshape(3, 3, n, n, n, n)
    elif mode == "onecentre":
        g = np.zeros((3, 3, n, n, n, n))
        for sh0, sh1, p0, p1 in mol.aoslice_by_atom():
            if p1 == p0:
                continue
            m = p1 - p0
            a = mol.intor('int2e_ip1ip2', 9, shls_slice=(sh0, sh1) * 4).reshape(3, 3, m, m, m, m)
            Ca = C[p0:p1]
            g += lib.einsum('xyijkl,ip,jq,kr,ls->xypqrs', a, Ca, Ca, Ca, Ca)
    else:
        raise ValueError(mode)
    g = g + g.transpose(0, 1, 3, 2, 4, 5)
    g = g + g.transpose(0, 1, 2, 3, 5, 4)
    return g


def spin_2rdm(ci, norb, nelec):
    """P_pqrs of the McWeeny-Mizuno formula from a CI vector (pyscf convention dm2[p,q,r,s] = <p+ r+ s q>)."""
    from pyscf.fci import direct_spin1
    (_, _), (aa, ab, bb) = direct_spin1.make_rdm12s(ci, norb, nelec)
    ba = ab.transpose(2, 3, 0, 1)
    abba = -ab.transpose(0, 3, 2, 1)        # <a+_pa a+_rb a_sa a_qb> = -dm2ab[p,s,r,q]
    baab = -ab.transpose(2, 1, 0, 3)        # <a+_pb a+_ra a_sb a_qa> = -dm2ab[r,q,p,s]
    return 0.5 * (aa + bb - ab - ba) - 0.5 * (abba + baab)


def dtensor_ssc(g_T, P, S):
    """First-order spin-spin D tensor (Hartree, traceless) from ssc_integrals and the spin 2-RDM P of the M = S state."""
    if S < 1:
        return np.zeros((3, 3))
    d = ALPHA2 / (S * (2 * S - 1)) * 0.5 * np.einsum('xypqrs,pqrs->xy', g_T, P)
    d = 0.5 * (d + d.T)
    return d - np.trace(d) / 3 * np.eye(3)


def daxial(D):
    """(D, E) of a traceless symmetric tensor, |Dzz| largest."""
    d = np.linalg.eigvalsh(D)
    d = d[np.argsort(abs(d))]
    return 1.5 * d[2], abs(0.5 * (d[0] - d[1]))
