"""
Partition control: the same orbitals, active space and exact reference as an existing cluster space, regrouped into
other clusters, so that only the partition changes between two TPSCI runs.

    python partition_control.py <src dir> <out dir> split|together

    split    benzyne sigma (2o) | pi (6o)          -> sigma_a (1o) | sigma_b (1o) | pi (6o)
             (the two sigma orbitals Pipek-Mezey localized onto the two dehydro carbons)
    together m-xylylene CH2 p | ring (6o) | CH2 p   -> (CH2 p, CH2 p) (2o) | ring (6o)
    halves   either source -> two 4-orbital clusters, each one radical orbital (benzyne sigma or CH2 p) + the 3 ring
             pi orbitals nearest its radical centre; both clusters are truncated by M, so the radical pair is split
             over truncated clusters (in the other partitions the radical orbitals sit in clusters too small to be
             truncated, and split vs together span the same space)

<src dir> holds exact.json and cmf_orbitals.npy (bz_cluster.py or xyl_cluster_pi.py). Writes <out dir>/cmf.npz,
cmf_ms0.npz, cmf_orbitals.npy and exact.json (the exact values copied: CASCI and CASCI-PDFT are invariant to
rotations within the active space, which is checked).
"""
import json, os, sys
import numpy as np
from pyscf import gto, scf, mcscf, fci
import pycmf

src, out, mode = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
ex = json.load(open(os.path.join(src, 'exact.json')))
mol = gto.M(atom=ex['geom'], basis=ex['basis'], spin=2, verbose=0, max_memory=12000)
mf = scf.ROHF(mol).run(conv_tol=1e-10)
S = mf.get_ovlp()
C = np.load(os.path.join(src, 'cmf_orbitals.npy'))
nc, na = int(ex['ncore']), int(ex['ncas'])
Cdoc, Cact, Cvir = C[:, :nc], C[:, nc:nc + na].copy(), C[:, nc + na:]
ao_atom = np.array([b[0] for b in mol.ao_labels(fmt=False)])
heavy = lambda c: int(np.argmax([float(c[ao_atom == a] @ (S @ c)[ao_atom == a]) for a in range(mol.natm)]))

if mode == 'split':
    assert ex['clusters'] == [[0, 1], [2, 3, 4, 5, 6, 7]], ex['clusters']
    # a 2x2 rotation that maximizes the Mulliken population of one orbital on the dehydro carbon carrying the
    # larger share (Pipek-Mezey can stop at the delocalized pair, e.g. p-benzyne at its singlet geometry)
    Cs = Cact[:, :2]
    pops = lambda a: (lambda A: 0.5 * (Cs[A].T @ (S @ Cs)[A] + (S @ Cs)[A].T @ Cs[A]))(ao_atom == a)
    cand = sorted(range(mol.natm), key=lambda a: -np.trace(pops(a)))[:2]
    w, u = np.linalg.eigh(pops(cand[0]))
    sig = Cs @ u
    at = [heavy(sig[:, i]) for i in range(2)]
    print('sigma localization: populations on atom %d %s' % (cand[0], np.round(w, 3)))
    assert at[0] != at[1], 'sigma orbitals not localized on two atoms: %s' % at
    Cact[:, :2] = sig[:, np.argsort(at)]
    clusters, fspace_hs, fspace_ms0 = [[0], [1], [2, 3, 4, 5, 6, 7]], [(1, 0), (1, 0), (3, 3)], [[1, 0], [0, 1], [3, 3]]
    print('sigma orbitals on atoms %s' % sorted(at))
elif mode == 'together':
    assert ex['clusters'] == [[0], [1, 2, 3, 4, 5, 6], [7]], ex['clusters']
    Cact = Cact[:, [0, 7, 1, 2, 3, 4, 5, 6]]
    clusters, fspace_hs, fspace_ms0 = [[0, 1], [2, 3, 4, 5, 6, 7]], [(2, 0), (3, 3)], [[1, 1], [3, 3]]
elif mode == 'halves':
    from pyscf import lo
    if ex['clusters'] == [[0, 1], [2, 3, 4, 5, 6, 7]]:                     # benzyne: localize the sigma pair
        Cs = Cact[:, :2]
        pops = lambda a: (lambda A: 0.5 * (Cs[A].T @ (S @ Cs)[A] + (S @ Cs)[A].T @ Cs[A]))(ao_atom == a)
        cand = sorted(range(mol.natm), key=lambda a: -np.trace(pops(a)))[:2]
        rad = Cs @ np.linalg.eigh(pops(cand[0]))[1]
        pi = Cact[:, 2:]
    else:                                                                  # m-xylylene pi: CH2 p are clusters 0 and 2
        assert ex['clusters'] == [[0], [1, 2, 3, 4, 5, 6], [7]], ex['clusters']
        rad, pi = Cact[:, [0, 7]], Cact[:, 1:7]
    pi = lo.PM(mol, pi).kernel()
    xyz = mol.atom_coords()
    rat = [heavy(rad[:, i]) for i in range(2)]
    pat = [heavy(pi[:, i]) for i in range(6)]
    assert len(set(rat)) == 2 and len(set(pat)) == 6, (rat, pat)
    # anchor of each half = the ring atom nearest the radical centre (itself for a benzyne)
    anchor = [min(set(pat), key=lambda a: np.linalg.norm(xyz[a] - xyz[r])) for r in rat]
    d = [np.linalg.norm(xyz[a] - xyz[anchor[0]]) - np.linalg.norm(xyz[a] - xyz[anchor[1]]) for a in pat]
    order = list(np.argsort(d, kind='stable'))
    A, B = order[:3], order[3:]
    Cact = np.hstack((rad[:, [0]], pi[:, A], rad[:, [1]], pi[:, B]))
    print('halves: radical atoms %s, ring pi atoms %s | %s' % (rat, [pat[i] for i in A], [pat[i] for i in B]))
    clusters, fspace_hs, fspace_ms0 = [[0, 1, 2, 3], [4, 5, 6, 7]], [(2, 2), (2, 2)], [[2, 2], [2, 2]]
else:
    raise ValueError(mode)

# the regrouped orbitals span the same active space: same CASCI energies
ci = mcscf.CASCI(mf, na, int(ex['nelecas']))
h1, ecore = ci.get_h1eff(np.hstack((Cdoc, Cact, Cvir)))
h2 = ci.get_h2eff(np.hstack((Cdoc, Cact, Cvir)))
for s in (0, 1):
    nel = (int(ex['nelecas']) // 2 + s, int(ex['nelecas']) // 2 - s)
    sol = fci.direct_spin0.FCI(mol) if s == 0 else fci.direct_spin1.FCI(mol)
    sol.conv_tol = 1e-12
    e = sol.kernel(h1, h2, na, nel, ecore=ecore)[0]
    ref = ex['casci'][str(s)]['E'] if str(s) in ex['casci'] else ex['casci'][s]['E']
    assert abs(e - ref) < 1e-8, (s, e, ref)
    print('CASCI S = %d %.10f matches the source' % (s, e))

cmf = pycmf.CMF(mf)
cmf.set_Cdoc(Cdoc)
cmf.set_Cact(Cact, clusters, fspace_hs)
cmf.set_Cvir(Cvir)
e_cmf = cmf.cmf_ci()
np.save(os.path.join(out, 'cmf_orbitals.npy'), cmf.get_mo_coeffs())
cmf.export_fermicg(os.path.join(out, 'cmf.npz'))
d = dict(np.load(os.path.join(out, 'cmf.npz')))
d['fspace'] = np.array(fspace_ms0)
np.savez(os.path.join(out, 'cmf_ms0.npz'), **d)
ex.update({'clusters': clusters, 'fspace_hs': fspace_hs, 'e_cmf': e_cmf, 'partition': mode, 'partition_src': src})
json.dump(ex, open(os.path.join(out, 'exact.json'), 'w'), indent=1, default=float)
print('%s partition, cMF %.8f -> %s' % (mode, e_cmf, out))
