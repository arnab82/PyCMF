"""
m-xylylene in a cluster active space for TPSCI: (12e, 12o) = the 8 pi orbitals and the sigma/sigma* of the two
ring-CH2 bonds, in three clusters

    A    = sigma(C1-C7), sigma*(C1-C7), pz(C7)          3e in 3o
    ring = pz of the six ring carbons                    6e in 6o
    B    = sigma(C3-C8), sigma*(C3-C8), pz(C8)          3e in 3o

At one geometry (CASSCF(8,8) optimum of the singlet or the triplet, diradical_gap.py): SA-CASSCF(12,12) over the
lowest singlet and triplet (equal weights), the active orbitals rotated into the clusters (pi and sigma blocks
separated by the plane, Pipek-Mezey within each block, assigned by atom), then the exact reference in these orbitals:
CASCI(12,12) of S = 0 and S = 1 and MC-PDFT (12 functionals) of both states; cMF on the high-spin (Ms = 1) reference
and the integrals for TPSChem (cmf.npz with the Ms = 0 Fock sector A (2,1), ring (3,3), B (1,2)).

    python xyl_cluster.py --geom mxyl/geom_T.xyz --out mxyl/cl_T [--basis cc-pvdz]

Writes <out>/cmf.npz, <out>/cmf_ms0.npz, <out>/cmf_orbitals.npy, <out>/exact.json.
"""
import argparse, json, os, time
import numpy as np
from pyscf import gto, scf, mcscf, fci, lo
from pyscf.mcscf import avas
import pycmf
from pycmf import pdft

HA2CM, HA2KCAL = 219474.6313705, 627.5094740631
FUNCS = ['tLDA', 'ftLDA', 'tPBE', 'ftPBE', 'tBLYP', 'ftBLYP', 'trevPBE', 'ftrevPBE', 'tOPBE', 'tM06L', 'tPBE0', 'MC23']
BOND_A, BOND_B = (0, 6), (2, 10)                 # (ring C, CH2 C) atom indices of the two ring-CH2 bonds (guess())

p = argparse.ArgumentParser()
p.add_argument('--geom', required=True)
p.add_argument('--out', required=True)
p.add_argument('--basis', default='cc-pvdz')
p.add_argument('--oocmf', action='store_true', help='optimize all orbitals (core, clusters, virtual) by triplet ooCMF '
               'before the exact reference and the TPSCI integrals; reads SA-CASSCF orbitals from --sa-from if given')
p.add_argument('--sa-from', default=None, help='directory with sa_mo.npy / sa_e.npy to reuse')
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)
t0 = time.time()
mol = gto.M(atom=args.geom, basis=args.basis, spin=2, verbose=0, max_memory=12000)
mf = scf.ROHF(mol).run(conv_tol=1e-10)
S = mf.get_ovlp()
ao_atom = np.array([b[0] for b in mol.ao_labels(fmt=False)])
assert mol.atom_symbol(6) == 'C' and mol.atom_symbol(10) == 'C', 'atom order differs from diradical_gap.guess()'


def pop(c, atoms):
    """Mulliken population of orbital c on a set of atoms"""
    sc = S @ c
    return sum(float(c[ao_atom == a] @ sc[ao_atom == a]) for a in atoms)


def lowdin(C):
    e, u = np.linalg.eigh(C.T @ S @ C)
    return C @ u @ np.diag(e ** -.5) @ u.T


# ---------------------------------------------------------------- starting active orbitals
# pi: AVAS on C 2pz (8 orbitals); sigma bonds: Boys-localized doubly occupied orbitals of the ROHF; sigma*: the
# out-of-phase combination of the two atomic halves of each bond, projected out of the occupied space
ncas_pi, _, mo_avas = avas.avas(mf, ['C 2pz'], canonicalize=False, verbose=0)
ndocc = (mol.nelectron - 2) // 2                                          # ROHF: 27 doubly occupied, 2 singly
occ = mf.mo_coeff[:, :ndocc]
zpar = lambda c: abs(float((S @ c)[[i for i, l in enumerate(mol.ao_labels()) if 'pz' in l]] @ c[[i for i, l in enumerate(mol.ao_labels()) if 'pz' in l]]))
sig_occ = occ[:, [i for i in range(ndocc) if zpar(occ[:, i]) < 0.1]]      # in-plane doubly occupied orbitals
loc = lo.Boys(mol, sig_occ).kernel()
bonds = []
for (a, b) in (BOND_A, BOND_B):
    k = int(np.argmax([pop(loc[:, i], (a, b)) for i in range(loc.shape[1])]))
    c = loc[:, k]
    print('sigma bond %d-%d: localized orbital with population %.3f on the two atoms' % (a, b, pop(c, (a, b))))
    ca = np.where(ao_atom == a, c, 0); cb = np.where(ao_atom == b, c, 0)
    na, nb = np.sqrt(ca @ S @ ca), np.sqrt(cb @ S @ cb)
    star = cb / nb * na - ca / na * nb                                    # out of phase, weights swapped
    bonds.append((c, star))
Cocc_all = mf.mo_coeff[:, :ndocc + 2]


def proj_out(c, C):
    return c - C @ (C.T @ S @ c)


# active guess: the AVAS pi space (8) + two bonds + two antibonds (antibonds orthogonal to all occupied)
ncore_avas = (mol.nelectron - 8) // 2
Cpi = mo_avas[:, ncore_avas:ncore_avas + 8]
Csig = np.column_stack([b for b, _ in bonds])
Cstar = np.column_stack([proj_out(s, Cocc_all) for _, s in bonds])
Cact0 = lowdin(np.hstack((Cpi, Csig, Cstar)))
# core: the doubly occupied space with the two bonds removed (and orthogonal to the pi space)
Pcore = proj_out(occ, Cact0)
Ccore = lowdin(Pcore @ np.linalg.svd(Pcore.T @ S @ Pcore)[0][:, :ndocc - 2 - 3])
C0 = np.hstack((Ccore, Cact0))
Cv = proj_out(np.eye(mol.nao), C0)
Cv = lowdin(Cv @ np.linalg.svd(Cv.T @ S @ Cv)[0][:, :mol.nao - C0.shape[1]])
mo0 = np.hstack((C0, Cv))
assert np.allclose(mo0.T @ S @ mo0, np.eye(mol.nao), atol=1e-8)
ncore, ncas, nelecas = Ccore.shape[1], 12, 12
assert 2 * ncore + nelecas == mol.nelectron


# ---------------------------------------------------------------- SA-CASSCF(12,12) over S = 0 and S = 1
def solver(s):
    sol = fci.addons.fix_spin_(fci.direct_spin1.FCI(mol), ss=s * (s + 1), shift=1.0)
    sol.nelec = (nelecas // 2 + s, nelecas // 2 - s)
    sol.spin = 2 * s
    sol.conv_tol, sol.max_cycle = 1e-10, 300
    return sol


sa_file = os.path.join(args.sa_from or args.out, 'sa_mo.npy')
if os.path.exists(sa_file):
    mo = np.load(sa_file)
    e_sa = float(np.load(os.path.join(args.sa_from or args.out, 'sa_e.npy')))
    print('SA-CASSCF(12,12) orbitals from %s' % sa_file)
else:
    mc = mcscf.CASSCF(mf, ncas, nelecas)
    mc.verbose = 0
    mcscf.addons.state_average_mix_(mc, [solver(0), solver(1)], [0.5, 0.5])
    mc.conv_tol = 1e-9
    mc.kernel(mo0)
    mo, e_sa = mc.mo_coeff, mc.e_tot
    np.save(sa_file, mo); np.save(os.path.join(args.out, 'sa_e.npy'), e_sa)
    print('SA-CASSCF(12,12): converged %s, E(av) %.8f (%.0f s)' % (mc.converged, e_sa, time.time() - t0), flush=True)

# ---------------------------------------------------------------- rotate the active orbitals into the clusters
Ca = mo[:, ncore:ncore + ncas]
pzidx = [i for i, l in enumerate(mol.ao_labels()) if 'pz' in l]
# split by the molecular plane: the z-odd (pi) and z-even (sigma) subspaces of the active space
Z = Ca.T @ S[:, pzidx] @ np.linalg.pinv(S[np.ix_(pzidx, pzidx)]) @ S[pzidx, :] @ Ca
w, v = np.linalg.eigh((Z + Z.T) / 2)
Cpi_a, Csig_a = Ca @ v[:, -8:], Ca @ v[:, :4]
print('plane split: pi weights %s, sigma weights %s' % (np.round(w[-8:].min(), 4), np.round(w[:4].max(), 4)))
Cpi_l = lo.PM(mol, Cpi_a).kernel()
Csig_l = lo.PM(mol, Csig_a).kernel()
heavy = lambda c: int(np.argmax([pop(c, (a,)) for a in range(mol.natm)]))
A, ring, B = [], [], []
for i in range(8):
    c = Cpi_l[:, i]; at = heavy(c)
    (A if at == 6 else B if at == 10 else ring).append(c)
for i in range(4):
    c = Csig_l[:, i]
    (A if pop(c, BOND_A) > pop(c, BOND_B) else B).append(c)
assert (len(A), len(ring), len(B)) == (3, 6, 3), (len(A), len(ring), len(B))
clusters_C = [np.column_stack(A), np.column_stack(ring), np.column_stack(B)]
Cact = np.hstack(clusters_C)
Cdoc, Cvir = mo[:, :ncore], mo[:, ncore + ncas:]
for name, Cc in zip(('A', 'ring', 'B'), clusters_C):
    print('cluster %-4s atoms (largest population): %s' % (name, [heavy(Cc[:, i]) for i in range(Cc.shape[1])]))

# ---------------------------------------------------------------- exact reference: CASCI(12,12) in the cluster orbitals
clusters = [[0, 1, 2], [3, 4, 5, 6, 7, 8], [9, 10, 11]]
fspace_hs = [(2, 1), (3, 3), (2, 1)]                     # Ms = 1 (triplet) reference for cMF
cmf = pycmf.CMF(mf)
cmf.set_Cdoc(Cdoc)
cmf.set_Cact(Cact, clusters, fspace_hs)
cmf.set_Cvir(Cvir)
e_cmf = cmf.cmf_ci()
e_cmf_ci = e_cmf
if args.oocmf:
    # ooCMF for the high-spin (triplet) product state: the orbitals that make the clusters most nearly independent
    cmf.verbose = 4
    cmf.chkfile = os.path.join(args.out, 'oocmf_chk.npy')
    e_cmf = cmf.kernel()
    assert cmf.converged, 'ooCMF not converged'
    Cdoc, Cact, Cvir = cmf.Cdoc, cmf.Cact, cmf.Cvir
    print('cMF-CI in SA-CASSCF cluster orbitals %.8f -> ooCMF %.8f (%.0f s)' % (e_cmf_ci, e_cmf, time.time() - t0), flush=True)
np.save(os.path.join(args.out, 'cmf_orbitals.npy'), cmf.get_mo_coeffs())
cmf.export_fermicg(os.path.join(args.out, 'cmf.npz'))
d = dict(np.load(os.path.join(args.out, 'cmf.npz')))
d['fspace'] = np.array([[2, 1], [3, 3], [1, 2]])           # Ms = 0: lowest roots are the singlet and the triplet
np.savez(os.path.join(args.out, 'cmf_ms0.npz'), **d)
print('cMF (Ms = 1 reference) %.8f' % e_cmf)

C = np.hstack((Cdoc, Cact, Cvir))
ci = mcscf.CASCI(mf, ncas, nelecas)
ci.canonicalization = False
h1, ecore = ci.get_h1eff(C)
h2 = ci.get_h2eff(C)
res = {'geom': args.geom, 'basis': args.basis, 'ncas': ncas, 'nelecas': nelecas, 'ncore': ncore, 'e_cmf': e_cmf, 'e_cmf_ci': e_cmf_ci, 'oocmf': args.oocmf,
       'sa_casscf': e_sa, 'casci': {}}
rdms = {}
for s in (0, 1):
    # singlet: the singlet-only solver in Ms = 0; triplet: lowest state of Ms = 1 (the quintet lies far above). A spin
    # penalty in Ms = 0 does not converge here (850k determinants) and returns a contaminated, too-high state
    nel = (nelecas // 2 + s, nelecas // 2 - s)
    sol = fci.direct_spin0.FCI(mol) if s == 0 else fci.direct_spin1.FCI(mol)
    sol.conv_tol, sol.max_cycle, sol.max_space = 1e-11, 300, 20
    e, civ = sol.kernel(h1, h2, ncas, nel, ecore=ecore)
    assert np.all(sol.converged), 'CASCI S = %d not converged' % s
    ss = fci.spin_op.spin_square(civ, ncas, nel)[0]
    assert abs(ss - s * (s + 1)) < 1e-4, 'CASCI S = %d: <S^2> = %.4f' % (s, ss)
    rdms[s] = sol.make_rdm12(civ, ncas, nel)
    res['casci'][s] = {'E': e, 'S2': ss}
    print('CASCI(12,12) S = %d: E %.10f <S^2> %.5f' % (s, e, ss), flush=True)
print('SA average of the CASCI states %.8f vs SA-CASSCF %.8f' % (
    (res['casci'][0]['E'] + res['casci'][1]['E']) / 2, e_sa))
scan = pdft.functional_scan(cmf, rdms, FUNCS)
res['J_casci'] = (res['casci'][0]['E'] - res['casci'][1]['E']) / 2 * HA2CM
res['gap_casci_kcal'] = (res['casci'][0]['E'] - res['casci'][1]['E']) * HA2KCAL
res['J_pdft'] = {x: scan[x][1] * HA2CM for x in FUNCS}
res['E_pdft'] = {x: {str(s): scan[x][0][s] for s in (0, 1)} for x in FUNCS}
res['J_wfn_rdm'] = scan['wfn'][1] * HA2CM
json.dump(res, open(os.path.join(args.out, 'exact.json'), 'w'), indent=1, default=float)
print('vertical dE_ST (kcal/mol): CASCI(12,12) %.3f; PDFT %s' % (res['gap_casci_kcal'], ' '.join(
    '%s %.2f' % (x, 2 * res['J_pdft'][x] / HA2CM * HA2KCAL) for x in FUNCS)))
print('J(<H> of RDMs) %.4f vs J(CASCI) %.4f cm-1; total %.0f s' % (res['J_wfn_rdm'], res['J_casci'], time.time() - t0))
