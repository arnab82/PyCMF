"""Phase 1: local spins and charges of the TPSCI (or PT1-cMF) states from their spin-free RDMs.

    python3 rdm_analysis.py ../svp/cmf_32e38o.npz ../svp/M25/rdms_t02.npz [more rdm files] > rdm_M25.md

For orbital sets A, B (the clusters: 1 = Cr A 3d4d, 2 = Cr B 3d4d, 3-5 = the three O 2p3p bridges) with the
spin-free 2RDM G[p,q,r,s] = sum_{st} <a+_ps a+_qt a_st a_rs> (tpsci_m.jl format) and the 1RDM D:

    s_p.s_q (p != q)  = -1/2 G[p,q,q,p] - 1/4 G[p,q,p,q]
    S_A.S_B           = sum_{p in A, q in B} s_p.s_q              (A, B disjoint)
    S_A^2             = sum_{p,q in A} (-1/2 G[p,q,q,p] - 1/4 G[p,q,p,q]) + 3/4 sum_{p in A} D[p,p]
    <N_A>, var(N_A)   = sum_{p in A} D[p,p],  sum_{p,q in A} G[p,q,p,q] + <N_A> - <N_A>^2

The total S^2 of every root (sum over all cluster pairs) is checked against S(S+1). The states have M_S = 0, so
their spin densities vanish; spin densities of the M_S = S components need the triplet (spin) density, which comes
with the transition-density code of phase 4.

Effective local spin: <S_A^2> = s(s+1). In a pure Heisenberg pair of two s = 3/2,
<SA.SB> = [S(S+1) - 15/2] / 2 = -3.75, -2.75, -0.75, 2.25 for S = 0..3.
"""
import sys
import numpy as np


def spin_blocks(G, D, idx):
    """Matrix <S_A.S_B> over the orbital sets idx (list of index arrays), diagonal = <S_A^2>."""
    nset = len(idx)
    out = np.zeros((nset, nset))
    Gx = np.einsum("pqqp->pq", G)
    Gc = np.einsum("pqpq->pq", G)
    T = -0.5 * Gx - 0.25 * Gc
    for a in range(nset):
        for b in range(nset):
            out[a, b] = T[np.ix_(idx[a], idx[b])].sum()
        out[a, a] += 0.75 * np.trace(D[np.ix_(idx[a], idx[a])])
    return out


def charge_blocks(G, D, idx):
    Gc = np.einsum("pqpq->pq", G)
    n = np.array([np.trace(D[np.ix_(i, i)]) for i in idx])
    var = np.array([Gc[np.ix_(i, i)].sum() + n[k] - n[k] ** 2 for k, i in enumerate(idx)])
    return n, var


def main(cmf_file, rdm_files):
    c = np.load(cmf_file)
    ci = c["cluster_index"]
    names = ["Cr_A", "Cr_B", "O_1", "O_2", "O_3"]
    idx = [np.where(ci == k)[0] for k in range(1, ci.max() + 1)]
    for f in rdm_files:
        d = np.load(f)
        dm1, dm2 = d["dm1"], d["dm2"]
        R = dm1.shape[-1]
        e = d["energies"]
        s2 = d["s2"] if "s2" in d.files else None
        print(f"## {f}\n")
        print("| root | E / Eh | S from <S^2> | <S_A^2> Cr | <S_B^2> Cr | s_eff Cr | <S_A.S_B> Cr-Cr | Heisenberg | "
              "<S_Cr.S_O> (sum) | sum <S_Oi^2> | N(Cr_A) | var N(Cr_A) | N(O) each | var N(O) |")
        print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for r in range(R):
            G, D = dm2[..., r], dm1[..., r]
            Sm = spin_blocks(G, D, idx)
            S2 = Sm.sum()
            S = (-1 + np.sqrt(1 + 4 * max(S2, 0))) / 2
            sA = (-1 + np.sqrt(1 + 4 * Sm[0, 0])) / 2
            heis = (S * (S + 1) - 7.5) / 2
            n, var = charge_blocks(G, D, idx)
            print(f"| {r} | {e[r]:.8f} | {S:.4f} | {Sm[0, 0]:.4f} | {Sm[1, 1]:.4f} | {sA:.4f} | {Sm[0, 1]:.4f} | "
                  f"{heis:.2f} | {Sm[:2, 2:].sum():.4f} | {np.trace(Sm[2:, 2:]):.4f} | {n[0]:.4f} | {var[0]:.4f} | "
                  + ", ".join(f"{x:.3f}" for x in n[2:]) + " | " + ", ".join(f"{x:.3f}" for x in var[2:]) + " |")
        print()
        print("Full <S_X.S_Y> matrix of each root (rows/cols " + ", ".join(names) + "):\n")
        for r in range(R):
            Sm = spin_blocks(dm2[..., r], dm1[..., r], idx)
            print(f"root {r}:")
            print("```")
            print(np.array2string(Sm, precision=4, suppress_small=True))
            print("```")
        print()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
