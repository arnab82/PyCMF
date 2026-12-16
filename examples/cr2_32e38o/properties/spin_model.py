"""Spin-Hamiltonian tools for an exchange-coupled pair of two S = 3/2 ions (Cr(III) d3), used by the properties study.

Conventions (as Riesen & Gudel, Chem. Phys. Lett. 1984, and the J study of results_svp/):

    H = -2J SA.SB - j (SA.SB)^2 + D_loc [SAz^2 + SBz^2 - 5/2] + D_AB [3 SAz SBz - SA.SB] + g muB B.(SA + SB)

z is the trigonal (Cr-Cr) axis. With x = SA.SB = [S(S+1) - 15/2]/2 the isotropic part gives
E(S) = -2J x - j x^2; with -2J = 128 cm-1, j = 1.6 cm-1 this reproduces the measured S=0-1 and S=1-2 gaps
(138, 267 cm-1). In the strong-exchange limit each multiplet S has an axial ZFS D_S [Sz^2 - S(S+1)/3] with
D_S = a_S D_loc + b_S D_AB (projection coefficients from `projection_coefficients`).
"""
import itertools
import numpy as np

CM_PER_HARTREE = 219474.6313705
MUB_CM_PER_T = 0.4668644735       # muB in cm-1 / T
KB_CM_PER_K = 0.6950348004        # kB in cm-1 / K
DIP_CM_A3 = 0.4329                # (mu0 / 4 pi) muB^2 in cm-1 A^3


def spin_ops(s):
    """Sx, Sy, Sz for spin s in the |s, m> basis, m = s, s-1, ..., -s."""
    m = np.arange(s, -s - 1, -1)
    sp = np.zeros((len(m), len(m)))
    for i in range(1, len(m)):
        sp[i - 1, i] = np.sqrt(s * (s + 1) - m[i] * (m[i] + 1))
    sx = (sp + sp.T) / 2
    sy = (sp - sp.T) / 2j
    return sx, sy, np.diag(m)


def pair_ops(sa=1.5, sb=1.5):
    """Operators of the pair in the product basis: SA (3), SB (3) as lists of matrices."""
    a, b = spin_ops(sa), spin_ops(sb)
    ia, ib = np.eye(a[0].shape[0]), np.eye(b[0].shape[0])
    return [np.kron(o, ib) for o in a], [np.kron(ia, o) for o in b]


def x_of_s(s, sa=1.5, sb=1.5):
    return (s * (s + 1) - sa * (sa + 1) - sb * (sb + 1)) / 2


def ladder(J, j=0.0, sa=1.5, sb=1.5):
    """E(S), S = |sa-sb| .. sa+sb, for H = -2J SA.SB - j (SA.SB)^2."""
    S = np.arange(abs(sa - sb), sa + sb + 1)
    x = x_of_s(S, sa, sb)
    return S, -2 * J * x - j * x ** 2


def fit_ladder(spins, energies, biquadratic=True):
    """Least-squares J (and j) from E(S) (any units); the zero of energy is a free parameter.
    Returns J, j, E0, rms residual, residuals."""
    spins, energies = np.asarray(spins, float), np.asarray(energies, float)
    x = x_of_s(spins)
    cols = [-2 * x, np.ones_like(x)] + ([-x ** 2] if biquadratic else [])
    A = np.array(cols).T
    p, *_ = np.linalg.lstsq(A, energies, rcond=None)
    res = energies - A @ p
    J, E0 = p[0], p[1]
    j = p[2] if biquadratic else 0.0
    return J, j, E0, np.sqrt(np.mean(res ** 2)), res


def ladder_ratios(spins, energies):
    """Gap ratios [E(S) - E(S-1)] / S / [E(1) - E(0)]: all 1 for a pure Heisenberg ladder."""
    order = np.argsort(spins)
    e = np.asarray(energies, float)[order]
    s = np.asarray(spins, float)[order]
    gaps = np.diff(e)
    return gaps / s[1:] / gaps[0]


def _total_spin_basis(sa=1.5, sb=1.5):
    """Eigenvectors of S^2, Sz of the pair, grouped by S with M = S..-S (phases by S- from the top state)."""
    A, B = pair_ops(sa, sb)
    St = [a + b for a, b in zip(A, B)]
    S2 = sum(o @ o for o in St).real
    Sz = St[2].real
    Sminus = (St[0] - 1j * St[1]).real
    vecs = {}
    w, v = np.linalg.eigh(S2 + 1e-3 * Sz)
    for S in np.arange(abs(sa - sb), sa + sb + 1):
        # top state: S^2 = S(S+1), Sz = S
        k = np.argmin(abs(np.diag(v.T @ S2 @ v) - S * (S + 1)) + abs(np.diag(v.T @ Sz @ v) - S))
        top = v[:, k]
        cols = [top]
        for M in np.arange(S, -S, -1):
            nxt = Sminus @ cols[-1]
            cols.append(nxt / np.linalg.norm(nxt))
        vecs[S] = np.array(cols).T
    return vecs, A, B


def project(op, S, sa=1.5, sb=1.5):
    """The (2S+1)x(2S+1) block of a pair operator in the multiplet S."""
    vecs, _, _ = _total_spin_basis(sa, sb)
    V = vecs[S]
    return V.conj().T @ op @ V


def projection_coefficients(sa=1.5, sb=1.5):
    """{S: (a_S, b_S)} with D_S = a_S D_loc + b_S D_AB, for the axial operators of the module docstring."""
    A, B = pair_ops(sa, sb)
    n = A[0].shape[0]
    loc = (A[2] @ A[2] + B[2] @ B[2]).real
    ab = (3 * A[2] @ B[2] - sum(a @ b for a, b in zip(A, B))).real
    out = {}
    for S in np.arange(abs(sa - sb), sa + sb + 1):
        if S < 1:
            continue
        _, _, sz = spin_ops(S)
        ref = sz @ sz - S * (S + 1) / 3 * np.eye(int(2 * S + 1))
        coef = []
        for op in (loc, ab):
            P = project(op, S, sa, sb).real
            P = P - np.trace(P) / P.shape[0] * np.eye(P.shape[0])
            coef.append(np.sum(P * ref) / np.sum(ref * ref))
        out[S] = tuple(coef)
    return out


def dipolar_dab(r_ang, g=2.0):
    """Point-dipole D_AB (cm-1) in the 3 SAz SBz - SA.SB form, for the moments along r: -g^2 (mu0/4pi) muB^2 / r^3."""
    return -g ** 2 * DIP_CM_A3 / r_ang ** 3


def pair_hamiltonian(J, j=0.0, D_loc=0.0, D_AB=0.0, B=(0.0, 0.0, 0.0), g=(2.0, 2.0, 2.0), sa=1.5, sb=1.5):
    """Full 16x16 pair Hamiltonian (cm-1, B in T, axial g = (gx, gy, gz) on each ion)."""
    A, Bo = pair_ops(sa, sb)
    x = sum(a @ b for a, b in zip(A, Bo))
    n = A[0].shape[0]
    H = -2 * J * x - j * x @ x
    H = H + D_loc * (A[2] @ A[2] + Bo[2] @ Bo[2] - (sa * (sa + 1) + sb * (sb + 1)) / 3 * np.eye(n))
    H = H + D_AB * (3 * A[2] @ Bo[2] - x)
    for k in range(3):
        H = H + g[k] * MUB_CM_PER_T * B[k] * (A[k] + Bo[k])
    return H


def chi_T(T, J, j=0.0, D_loc=0.0, D_AB=0.0, g=2.0, direction=None, dB=1e-3):
    """chi T in cm3 K mol-1 (powder average unless direction is given) from -d2F/dB2 at B -> 0, numerically."""
    NA_MUB2_OVER_KB = 0.375147   # N_A muB^2 / (3 kB) per g^2 S(S+1) -> cm3 K mol-1 (=0.125049 * 3)
    dirs = [np.array(direction, float)] if direction is not None else [np.eye(3)[k] for k in range(3)]
    T = np.atleast_1d(np.asarray(T, float))
    out = np.zeros_like(T)
    for d in dirs:
        M = []
        for sgn in (-1, 1):
            w = np.linalg.eigvalsh(pair_hamiltonian(J, j, D_loc, D_AB, B=sgn * dB * d, g=(g, g, g)))
            M.append(w)
        e0 = np.linalg.eigvalsh(pair_hamiltonian(J, j, D_loc, D_AB, g=(g, g, g)))
        for i, t in enumerate(T):
            beta = 1 / (KB_CM_PER_K * t)
            def lnZ(w):
                return np.log(np.sum(np.exp(-beta * (w - e0.min()))))
            # chi = kT d2 lnZ / dB2 (per molecule, cm-1/T^2) -> molar cgs
            d2 = (lnZ(M[0]) + lnZ(M[1]) - 2 * lnZ(e0)) / dB ** 2
            chi_cm_T2 = d2 / beta
            # 1 cm-1/T^2 per molecule = N_A * (hc*100) / (1e-4 T/G)^2 ... -> cm3/mol: factor below
            out[i] += chi_cm_T2 * t / len(dirs)
    # conversion: chi(molar, cgs emu) = N_A * chi_mol(erg/G^2); 1 cm-1 = 1.98645e-16 erg, 1 T = 1e4 G
    return out * 6.02214076e23 * 1.98644586e-16 / 1e8
