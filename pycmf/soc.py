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
    from pyscf.fci import cistring
    ss = 0.5 * twos * (0.5 * twos + 1)
    dim = cistring.num_strings(norb, na) * cistring.num_strings(norb, nb)
    dense = kw.pop("dense", None)
    if dense is None:
        # Davidson from determinant guesses can miss whole symmetry blocks (e.g. degenerate pi states of a linear
        # molecule): small spaces are diagonalized exactly
        dense = dim <= 4000
    if dense:
        kw.pop("shift", None); kw.pop("conv_tol", None)
        addr, H = fci.direct_spin1.pspace(h1, h2, norb, (na, nb), np=dim)
        w, v = np.linalg.eigh(H)
        es, cis = [], []
        for k in range(len(w)):
            c = np.zeros(dim)
            c[addr] = v[:, k]
            c = c.reshape(cistring.num_strings(norb, na), cistring.num_strings(norb, nb))
            if abs(fci.spin_op.spin_square0(c, norb, (na, nb))[0] - ss) < 1e-6:
                es.append(w[k] + ecore)
                cis.append(c)
            if len(es) == nroots:
                break
    else:
        solver = fci.direct_spin1.FCI()
        solver = fci.addons.fix_spin_(solver, ss=ss, shift=kw.pop("shift", 0.5))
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
    def trans(I, J):
        (_, _, neI, (daI, dbI)), (_, _, neJ, (daJ, dbJ)) = basis[I], basis[J]
        return _trans(daI, dbI, daJ, dbJ, neI, neJ)
    return _matrices_from_blocks(len(basis), trans, ops, norb)


def _matrices_from_blocks(n, trans, ops, norb):
    """Operator matrices over n spin-orbital-free basis functions from trans(I, J) -> {'aa','bb'} | {'ab'} | {'ba'}
    (the nonzero spin blocks of <I| a+_p a_q |J>, see one_body_spin_matrices)."""
    res = {name: np.zeros((3, n, n), complex) for name in ops}
    res['S'] = np.zeros((3, n, n), complex)
    eye = np.eye(norb)
    for I in range(n):
        for J in range(n):
            t = trans(I, J)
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


# ----------------------------------------------------------------------------------------------- spin-spin coupling
def ssc_integrals(mol, mo, atoms=None):
    """(pq|f_kl|rs) (3, 3, n, n, n, n), f_kl = d/dr1_k d/dr2_l (1/r12): the traceless part equals the dipolar
    (delta_kl r^2 - 3 r_k r_l) / r^5 (the contact term is isotropic). atoms: restrict the AOs to these atoms
    (local SSC for large molecules; the MO coefficients are truncated to them)."""
    from pyscf import gto, ao2mo
    if atoms is not None:
        atoms = sorted(atoms)
        sl = mol.aoslice_by_atom()
        rows = np.concatenate([np.arange(sl[a, 2], sl[a, 3]) for a in atoms])
        sub = mol.copy()
        sub.build(atom=[(mol.atom_symbol(a), mol.atom_coord(a)) for a in atoms], unit="Bohr", basis=mol.basis,
                  charge=0, spin=None, verbose=0)
        mol, mo = sub, mo[rows]
    n = mo.shape[1]
    I = ao2mo.general(mol, (mo, mo, mo, mo), intor="int2e_ip1ip2", comp=9, aosym="s1", compact=False)
    I = I.reshape(3, 3, n, n, n, n)
    return I + I.transpose(0, 1, 3, 2, 4, 5) + I.transpose(0, 1, 2, 3, 5, 4) + I.transpose(0, 1, 3, 2, 5, 4)


def ssc_dtensor(fint, dm2aa, dm2ab, dm2bb, S):
    """First-order spin-spin D tensor (Hartree, traceless) of the M_S = S component of a spin-S state.

    fint: ssc_integrals; dm2xy[p,q,r,s] = <a+_p,x a+_r,y a_s,y a_q,x> (pyscf make_rdm12s). With the rank-2 spin
    density Q = 2/3 G^zz - 1/3 (G^xx + G^yy),
        D_kl = 3 g_e^2 alpha^2 / (8 S (2S - 1)) sum_pqrs (pq|f_kl|rs) Q_pqrs
    (H_SS = g_e^2 alpha^2 / 4 sum_{i<j} s_i.T_ij.s_j, Wigner-Eckart for the rank-2 spin part).
    """
    dm2ba = dm2ab.transpose(2, 3, 0, 1)
    gzz = 0.25 * (dm2aa + dm2bb - dm2ab - dm2ba)
    gxy = -0.5 * (dm2ab.transpose(0, 3, 2, 1) + dm2ab.transpose(2, 1, 0, 3))
    Q = 2 / 3 * gzz - 1 / 3 * gxy
    D = 3 * G_E ** 2 * ALPHA2 / (8 * S * (2 * S - 1)) * np.einsum("klpqrs,pqrs->kl", fint, Q)
    D = 0.5 * (D + D.T)
    return D - np.trace(D) / 3 * np.eye(3)


def dtensor_parameters(D):
    """D (axial, |Dzz| largest) and E (>= 0) of a traceless symmetric tensor, and its principal axes."""
    d, vec = np.linalg.eigh(D)
    order = np.argsort(abs(d))
    dx, dy, dz = d[order]
    return 1.5 * dz, abs(0.5 * (dx - dy)), vec[:, order]


# ----------------------------------------------------------------------------------------------- SI-SOC from densities
def clebsch_gordan(j1, m1, j2, m2, J, M):
    """<j1 m1; j2 m2 | J M> (Condon-Shortley), half-integers allowed (Racah's formula)."""
    from math import factorial, sqrt
    if abs(m1 + m2 - M) > 1e-9 or not (abs(j1 - j2) - 1e-9 <= J <= j1 + j2 + 1e-9):
        return 0.0
    if abs(m1) > j1 + 1e-9 or abs(m2) > j2 + 1e-9 or abs(M) > J + 1e-9:
        return 0.0
    f = lambda x: factorial(int(round(x)))
    pre = sqrt((2 * J + 1) * f(J + j1 - j2) * f(J - j1 + j2) * f(j1 + j2 - J) / f(j1 + j2 + J + 1))
    pre *= sqrt(f(J + M) * f(J - M) * f(j1 - m1) * f(j1 + m1) * f(j2 - m2) * f(j2 + m2))
    s = 0.0
    for k in range(0, int(round(j1 + j2 + J)) + 1):
        args = [k, j1 + j2 - J - k, j1 - m1 - k, j2 + m2 - k, J - j2 + m1 + k, J - j1 - m2 + k]
        if min(args) < -1e-9:
            continue
        s += (-1) ** k / np.prod([f(a) for a in args])
    return pre * s


def reduced_spin_densities(spins, Tz, X=None, tol=1e-8):
    """Reduced matrix elements R[I][J] (norb, norb) of the spin-density tensor s_pq (rank 1) between spin-free states,
    <I S M| s_k |J S' M'> = <S' M'; 1 k | S M> R[I][J], with s_{+1} = -s+/sqrt2, s_0 = s_z, s_{-1} = s-/sqrt2,
    s+_pq = a+_pa a_qb, s_z,pq = (a+_pa a_qa - a+_pb a_qb)/2, s-_pq = a+_pb a_qa.

    Input: transition densities between the components of lowest M_S >= 0 (m0 = 0 or 1/2, common to all states)
      Tz[I, J] = <I m0| (a+a)_aa - (a+a)_bb |J m0>   (n, n, norb, norb)
      X[I, J]  = <I m0+1| a+_a a_b |J m0>             (n, n, norb, norb), needed for Delta S = 0 with integer S
    Each R comes from Tz where its Clebsch-Gordan coefficient is nonzero, else from X.
    Returns R (n, n, norb, norb) and the max deviation between the two routes where both apply (a check).
    """
    n = len(spins)
    m0 = 0.5 * (round(2 * spins[0]) % 2)
    R = np.zeros(Tz.shape, dtype=complex)
    dev = 0.0
    for I in range(n):
        for J in range(n):
            S, Sp = spins[I], spins[J]
            if abs(S - Sp) > 1 + 1e-9:
                continue
            cz = clebsch_gordan(Sp, m0, 1, 0, S, m0)
            cx = clebsch_gordan(Sp, m0, 1, 1, S, m0 + 1) if X is not None and S >= m0 + 1 - 1e-9 else 0.0
            rz = 0.5 * Tz[I, J] / cz if abs(cz) > tol else None
            rx = -X[I, J] / (np.sqrt(2) * cx) if abs(cx) > tol else None
            if rz is not None and rx is not None:
                dev = max(dev, np.abs(rz - rx).max())
            if rz is not None:
                R[I, J] = rz
            elif rx is not None:
                R[I, J] = rx
            elif S > 0 or Sp > 0:
                raise ValueError(f"no density gives R for states {I}, {J} (S = {S}, {Sp}); X needed")
    return R, dev


def si_soc_from_densities(spins, energies, Dsf, R, h_so_mo, norb, extra_ops=None, hermitian_tol=1e-6):
    """SI-SOC as si_soc, from spin-free states given only by densities (TPSCI or any CI with one M_S component).

    spins (n,), energies (n,) Hartree; Dsf[I, J] (n, n, norb, norb) spin-free transition 1RDM <I|E_pq|J> (used for
    S_I = S_J only); R from reduced_spin_densities. All M_S components are generated by the Wigner-Eckart theorem.
    States that are spin eigenfunctions only approximately (TPSCI) make H slightly non-Hermitian: its anti-Hermitian
    part (Hartree, returned as 'antihermitian') must stay below hermitian_tol and is dropped.
    """
    comps = []
    for i, S in enumerate(spins):
        for m in np.arange(S, -S - 1, -1):
            comps.append((i, int(round(2 * m))))
    def trans(a, b):
        (I, m2a), (J, m2b) = comps[a], comps[b]
        S, Sp, M, Mp = spins[I], spins[J], m2a / 2, m2b / 2
        if abs(S - Sp) > 1 + 1e-9 or abs(M - Mp) > 1 + 1e-9:
            return {}
        r = R[I, J]
        if m2a == m2b:
            sz = clebsch_gordan(Sp, Mp, 1, 0, S, M) * r
            e = Dsf[I, J] if abs(S - Sp) < 1e-9 else 0.0
            return {'aa': 0.5 * e + sz, 'bb': 0.5 * e - sz}
        if m2a == m2b + 2:
            return {'ab': -np.sqrt(2) * clebsch_gordan(Sp, Mp, 1, 1, S, M) * r}
        if m2a == m2b - 2:
            return {'ba': np.sqrt(2) * clebsch_gordan(Sp, Mp, 1, -1, S, M) * r}
        return {}
    ops = {'SO': ('spin', h_so_mo)}
    if extra_ops:
        ops.update(extra_ops)
    mats = _matrices_from_blocks(len(comps), trans, ops, norb)
    H = np.diag([energies[i] for i, _ in comps]).astype(complex) + mats['SO'].sum(axis=0)
    # approximate spin eigenstates (selected CI) give a small anti-Hermitian part: reported, then removed
    antiherm = np.abs(H - H.conj().T).max() / 2
    if antiherm > hermitian_tol:
        raise ValueError(f"H_SO anti-Hermitian part {antiherm:.2e} Eh > {hermitian_tol:.1e}: states not spin pure?")
    H = 0.5 * (H + H.conj().T)
    e, c = np.linalg.eigh(H)
    return dict(e=e, c=c, H=H, mats=mats, basis=comps, states=None, antihermitian=antiherm)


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
