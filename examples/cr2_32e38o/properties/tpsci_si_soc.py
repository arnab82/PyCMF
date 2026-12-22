"""SI-SOC of the TPSCI states of Cr2 (phase 5): spin-orbit levels, D and g of each pair multiplet.

    python3 tpsci_si_soc.py ../svp/M10/soc_dens_t02.npz ../svp/somf_cmf_amfi.npz [--pt2 ../svp/M10/rdms_t02.npz]
                            [--drop-3p] [--out result.json]

Densities from ../../properties/tpsci_soc/tpsci_soc_densities.jl (M_S = 0 states and their S+ partners), SOMF from
somf_cmf.py. Spin-free diagonal: TPSCI variational energies, or TPSCI+PT2 (--pt2: e2a of the rdms file of the same
threshold). No PDFT energies on the diagonal (Arnab's rule).
--drop-3p: zero h_SO on the Cr 3p orbitals that the ooCMF rotated into the Cr clusters (orbitals with Cr 3p
character; see README), to measure their effect.
For each multiplet S >= 1 of the ground manifold: des Cloizeaux Heff on its 2S+1 components -> D, E (cm-1), axes,
g (principal values), projection quality.
"""
import argparse, json, os, sys
import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "..", "..", ".."))
from pycmf import soc

CM = soc.HARTREE2CM
p = argparse.ArgumentParser()
p.add_argument("dens")
p.add_argument("somf")
p.add_argument("--pt2", default="")
p.add_argument("--drop-3p", action="store_true")
p.add_argument("--p3-orbitals", default="", help="comma-separated active orbital indices treated as Cr 3p")
p.add_argument("--energies", default="", help="json with per-root energies (tpsci_pdft.py --all-roots) for the diagonal")
p.add_argument("--key", default="", help="key in --energies, e.g. e_pdft_tPBE (energies of every root, same order)")
p.add_argument("--s2mat", default="", help="npz with s2mat (tpsci_s2_matrix.jl) when the densities file lacks it")
p.add_argument("--no-purify", action="store_true", help="use the TPSCI roots as they are")
p.add_argument("--out", default="")
a = p.parse_args()

t = np.load(a.dens)
s = np.load(a.somf)
hso, L = s["hso"].copy(), s["L"]
norb = hso.shape[1]
if a.drop_3p:
    idx = [int(x) for x in a.p3_orbitals.split(",")]
    hso[:, idx, :] = 0
    hso[:, :, idx] = 0
def spin_of(s2):
    return (-1 + np.sqrt(1 + 4 * np.maximum(s2, 0))) / 2


def purify(t, s2mat, e):
    """Rotate the roots into eigenstates of S^2 within their span (near-degenerate S = 1 / S = 2 pair states that
    selected CI leaves mixed), then re-diagonalize the spin-free H within each spin. Returns spins, energies, dsf, tz,
    x (rotated; x renormalized with the new S) and the S^2 residual (leakage out of the root space)."""
    s2v = t["s2"]
    Mz = float(np.ravel(t["ms2"])[0]) / 2 if "ms2" in t.files else 0.0   # M_S of the states
    nn = lambda S: S * (S + 1) - Mz * (Mz + 1)                              # |S+ |S, M>|^2
    xs = t["x_scale"] if "x_scale" in t.files else np.array(
        [1 / np.sqrt(nn(S)) if nn(S) > 0.25 else 0.0 for S in spin_of(s2v)])
    xraw = np.where(xs[:, None, None, None] > 0, t["x"] / np.where(xs > 0, xs, 1)[:, None, None, None], 0.0)
    w, U = np.linalg.eigh(0.5 * (s2mat + s2mat.T))
    S = np.round(2 * spin_of(w)) / 2
    leak = np.abs(w - S * (S + 1)).max()
    H = U.T @ np.diag(e) @ U
    W, enew = U.copy(), np.zeros(len(e))
    for sv in np.unique(S):
        idx = np.where(S == sv)[0]
        ev, V = np.linalg.eigh(H[np.ix_(idx, idx)])
        W[:, idx], enew[idx] = U[:, idx] @ V, ev
    o = np.argsort(enew)
    W, enew, S = W[:, o], enew[o], S[o]
    rot = lambda A: np.einsum("kI,lJ,klpq->IJpq", W, W, A, optimize=True)
    xr = rot(xraw)
    scale = np.array([1 / np.sqrt(nn(v)) if nn(v) > 0.25 else 0.0 for v in S])
    return S, enew, rot(t["dsf"]), rot(t["tz"]), xr * scale[:, None, None, None], leak, W


s2 = t["s2"]
e = t["e"].copy()
if a.pt2:
    e = e + np.load(a.pt2)["e2a"]
if a.energies:
    # roots of another method (PT1-cMF, ...) are paired with the TPSCI roots by spin and by energy rank within each
    # spin, each ranked by its own reference energies (e_tpsci of the json: for TPSCI-PDFT the same roots, identity)
    import json as _json
    ej = _json.load(open(a.energies))
    vals = np.array(ej[a.key], dtype=float)
    if "s2" in ej and "e_tpsci" in ej:
        sj = np.round(2 * spin_of(np.array(ej["s2"]))) / 2
        st = np.round(2 * spin_of(s2)) / 2
        rj, rt = np.array(ej["e_tpsci"]), e
        enew = np.full(len(e), np.nan)
        for sv in np.unique(st):
            it = [i for i in np.argsort(rt) if st[i] == sv]
            ij = [i for i in np.argsort(rj) if sj[i] == sv]
            if len(ij) < len(it):
                raise SystemExit(f"--energies: {len(ij)} roots of S = {sv} for {len(it)} TPSCI roots")
            for x, y in zip(it, ij):
                enew[x] = vals[y]
        e = enew
    else:
        assert len(vals) == len(s2), "--energies: one energy per root"
        e = vals
s2mat = t["s2mat"] if "s2mat" in t.files else (np.load(a.s2mat)["s2mat"] if a.s2mat else None)
if s2mat is not None and not a.no_purify:
    spins, e, dsf, tz, x, leak, W = purify(t, s2mat, e)
    print(f"spin purification: max |<S^2> - S(S+1)| of the roots {np.abs(s2 - np.round(2 * spin_of(s2)) / 2 * (np.round(2 * spin_of(s2)) / 2 + 1)).max():.3f}"
          f" -> {leak:.1e} after rotation (residual = contamination from outside the {len(e)} roots)")
else:
    spins = np.round(2 * spin_of(s2)) / 2
    dsf, tz, x = t["dsf"], t["tz"], t["x"]
    if np.abs(s2 - spins * (spins + 1)).max() > 1e-2:
        raise SystemExit("roots are spin mixed: give --s2mat (tpsci_s2_matrix.jl) or use a densities file with s2mat")
R, dev = soc.reduced_spin_densities(list(spins), tz, x)
res = soc.si_soc_from_densities(list(spins), e, dsf, R, hso, norb, extra_ops={"L": ("space", L)})
print(f"roots: S = {spins.tolist()}, |S+psi|^2/S(S+1) = {np.round(t['splus_norm2'], 6).tolist()}, "
      f"Tz/X consistency {dev:.1e}, anti-Hermitian part of H {res['antihermitian'] * CM:.1e} cm-1")
print("spin-free (cm-1):", np.round((e - e.min()) * CM, 3).tolist())
eso = (res["e"] - res["e"][0]) * CM
print("SO levels (cm-1):", np.round(eso, 4).tolist())
out = dict(spins=spins.tolist(), e_sf_cm=((e - e.min()) * CM).tolist(), e_so_cm=eso.tolist(), pt2=bool(a.pt2),
           diagonal=(a.key or ("TPSCI+PT2" if a.pt2 else "TPSCI")),
           drop_3p=a.drop_3p, multiplets={})
for i in np.argsort(e):
    S = spins[i]
    if S < 1:
        continue
    Heff, Ct, idx, q = soc.effective_hamiltonian(res, i, int(2 * S + 1))
    D, Dax, E, axes, rms = soc.fit_dtensor(Heff * CM, S)
    g = soc.fit_gtensor(res, Ct, idx, S)
    gp = soc.gtensor_principal(g)
    print(f"  root {i} S = {S:g}: D = {Dax:+.5f} cm-1, E = {E:.5f}, z axis {np.round(axes[:, 2], 3).tolist()}, "
          f"g = {np.round(gp, 5).tolist()}, projection {q:.6f}, fit rms {rms:.1e}")
    out["multiplets"][int(i)] = dict(S=S, D=Dax, E=E, D_tensor=D.tolist(), axes=axes.tolist(), g=gp.tolist(),
                                     g_tensor=g.tolist(), projection=q, rms=rms)
if a.out:
    json.dump(out, open(a.out, "w"), indent=1)
