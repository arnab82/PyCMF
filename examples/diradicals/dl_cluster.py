"""
Delocalized pi diradicals, trimethylenemethane C(CH2)3 and tetramethyleneethane (CH2)2C-C(CH2)2, in a cluster active
space for TPSCI: the pi orbitals (C 2pz) plus the sigma/sigma* of every C-CH2 bond.

    TMM (10e, 10o) = 4 pi + 3 x (sigma, sigma*)        TME (14e, 14o) = 6 pi + 4 x (sigma, sigma*)

Partitions (the same orbitals, so the same exact reference):
    radicals  core = pz of the central carbon(s) + all sigma/sigma*      (TMM 7e in 7o, TME 10e in 10o)
              + one 1-orbital cluster per CH2 pz                          (the radical centres, exact at any M)
    halves    (TME only, --halves-from) two allyl clusters, each a central carbon, its two CH2 and their two
              bonds (7e in 7o each): the radical centres inside clusters that M truncates

At one planar geometry (CASSCF optimum of the singlet or the triplet from diradical_gap.py --mol tmm|tme): starting
orbitals pi = AVAS C 2pz, sigma = Boys-localized C-CH2 bonds of the triplet ROHF, sigma* = their out-of-phase
combination; the pi block localized (Pipek-Mezey) and assigned by atom; then ooCMF of the high-spin (Ms = 1) product
state for all orbitals; then the exact reference, CASCI of S = 0 and S = 1 and MC-PDFT (12 functionals), and the
integrals for TPSChem (cmf.npz, and cmf_ms0.npz in an Ms = 0 Fock sector).

    python dl_cluster.py --geom tmm/geom_T.xyz --out tmm/cl_T
    python dl_cluster.py --geom tme/geom_T.xyz --out tme/halves_T --halves-from tme/cl_T

Writes the same files as xyl_cluster.py (exact.json records clusters, fspace_hs and space for xyl_analyze.py).
"""
import argparse, json, os, shutil, time
import numpy as np
from pyscf import gto, scf, mcscf, fci, lo
from pyscf.mcscf import avas
import pycmf
from pycmf import pdft

HA2CM, HA2KCAL = 219474.6313705, 627.5094740631
FUNCS = ['tLDA', 'ftLDA', 'tPBE', 'ftPBE', 'tBLYP', 'ftBLYP', 'trevPBE', 'ftrevPBE', 'tOPBE', 'tM06L', 'tPBE0', 'MC23']

p = argparse.ArgumentParser()
p.add_argument('--geom', required=True)
p.add_argument('--out', required=True)
p.add_argument('--basis', default='cc-pvdz')
p.add_argument('--halves-from', default=None, help='regroup the orbitals of this radicals-partition run (TME) into '
               'two allyl halves; no new orbital optimization, the exact reference is copied')
p.add_argument('--algorithm', default='lbfgs', help="ooCMF optimizer, 'lbfgs' or 'newton'")
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)
t0 = time.time()
mol = gto.M(atom=args.geom, basis=args.basis, spin=2, verbose=0, max_memory=12000)
mf = scf.ROHF(mol).run(conv_tol=1e-10)
S = mf.get_ovlp()
ao_atom = np.array([b[0] for b in mol.ao_labels(fmt=False)])
xyz = mol.atom_coords() * 0.52917721092
dist = lambda a, b: float(np.linalg.norm(xyz[a] - xyz[b]))
C_at = [a for a in range(mol.natm) if mol.atom_symbol(a) == 'C']
H_at = [a for a in range(mol.natm) if mol.atom_symbol(a) == 'H']
nH = {a: sum(dist(a, h) < 1.25 for h in H_at) for a in C_at}
term = [a for a in C_at if nH[a] == 2]                                      # CH2 radical-centre carbons
cent = [a for a in C_at if nH[a] == 0]                                      # central carbons
bonds = [(c, t) for c in cent for t in term if dist(c, t) < 1.65]           # C-CH2 bonds
assert len(term) + len(cent) == len(C_at) and len(bonds) == len(term), (term, cent, bonds)
npi, nb = len(C_at), len(bonds)
ncas = nelecas = npi + 2 * nb
pz = [i for i, l in enumerate(mol.ao_labels()) if 'pz' in l]
assert np.abs(xyz[:, 2]).max() < 1e-3, 'the molecule has to lie in the xy plane'


def pop(c, atoms):
    sc = S @ c
    return sum(float(c[ao_atom == a] @ sc[ao_atom == a]) for a in atoms)


heavy = lambda c: int(np.argmax([pop(c, (a,)) for a in range(mol.natm)]))


def lowdin(C):
    e, u = np.linalg.eigh(C.T @ S @ C)
    return C @ u @ np.diag(e ** -.5) @ u.T


def proj_out(c, C):
    return c - C @ (C.T @ S @ c)


def zw(C):
    """weight of each column of C in the pz (out-of-plane) AO space"""
    Z = C.T @ S[:, pz] @ np.linalg.pinv(S[np.ix_(pz, pz)]) @ S[pz, :] @ C
    return np.diag(Z)


def split_plane(Ca):
    Z = Ca.T @ S[:, pz] @ np.linalg.pinv(S[np.ix_(pz, pz)]) @ S[pz, :] @ Ca
    w, v = np.linalg.eigh((Z + Z.T) / 2)
    ns = ncas - npi
    assert w[:ns].max() < 1e-3 and w[ns:].min() > 0.99, w
    return Ca @ v[:, ns:], Ca @ v[:, :ns]                                    # pi, sigma


ncore = (mol.nelectron - nelecas) // 2
space = '%s pi%d+sigma%d(%de,%do)' % ('TMM' if len(cent) == 1 else 'TME', npi, 2 * nb, nelecas, ncas)
print('%s: central C %s, CH2 C %s, bonds %s' % (space, cent, term, bonds), flush=True)

if args.halves_from:
    # ------------------------------------------------------------ regroup the orbitals of a radicals-partition run
    assert len(cent) == 2, 'halves partition is for TME'
    src = json.load(open(os.path.join(args.halves_from, 'exact.json')))
    mo = np.load(os.path.join(args.halves_from, 'cmf_orbitals.npy'))
    Cdoc, Cact, Cvir = mo[:, :ncore], mo[:, ncore:ncore + ncas], mo[:, ncore + ncas:]
    Cpi, Csig = split_plane(Cact)
    Cpi, Csig = lo.PM(mol, Cpi).kernel(), lo.PM(mol, Csig).kernel()
    side = {c: [c] + [t for (cc, t) in bonds if cc == c] for c in cent}     # heavy atoms of each allyl half
    half = {c: [] for c in cent}
    for i in range(npi):
        at = heavy(Cpi[:, i])
        half[[c for c in cent if at in side[c]][0]].append(Cpi[:, i])
    for i in range(2 * nb):
        c_ = Csig[:, i]
        half[max(cent, key=lambda c: pop(c_, side[c]))].append(c_)
    assert all(len(v) == 7 for v in half.values()), {c: len(v) for c, v in half.items()}
    Cnew = np.hstack([np.column_stack(half[c]) for c in cent])
    P = lambda C: C @ C.T
    assert np.abs(P(Cnew) - P(Cact)).max() < 1e-8, 'regrouping changed the active space'
    clusters, fspace_hs, fspace_ms0 = [list(range(7)), list(range(7, 14))], [(4, 3), (4, 3)], [[4, 3], [3, 4]]
    cmf = pycmf.CMF(mf)
    cmf.set_Cdoc(Cdoc); cmf.set_Cact(Cnew, clusters, fspace_hs); cmf.set_Cvir(Cvir)
    e_cmf = cmf.cmf_ci()
    np.save(os.path.join(args.out, 'cmf_orbitals.npy'), cmf.get_mo_coeffs())
    cmf.export_fermicg(os.path.join(args.out, 'cmf.npz'))
    d = dict(np.load(os.path.join(args.out, 'cmf.npz')))
    d['fspace'] = np.array(fspace_ms0)
    np.savez(os.path.join(args.out, 'cmf_ms0.npz'), **d)
    res = dict(src, clusters=clusters, fspace_hs=fspace_hs, e_cmf=e_cmf, e_cmf_ci=e_cmf, oocmf=False,
               partition='halves', partition_src=args.halves_from)
    json.dump(res, open(os.path.join(args.out, 'exact.json'), 'w'), indent=1, default=float)
    print('halves: cMF-CI %.8f in the orbitals of %s (ooCMF there %.8f) -> %s (%.0f s)' % (
        e_cmf, args.halves_from, src['e_cmf'], args.out, time.time() - t0))
    raise SystemExit

# ---------------------------------------------------------------- starting active orbitals
n_pi, _, mo_avas = avas.avas(mf, ['C 2pz'], canonicalize=False, verbose=0)
assert n_pi == npi, (n_pi, npi)
nc_avas = (mol.nelectron - npi) // 2
Cpi0 = mo_avas[:, nc_avas:nc_avas + npi]
ndocc = (mol.nelectron - 2) // 2
occ = mf.mo_coeff[:, :ndocc]
sig_occ = occ[:, zw(occ) < 0.1]
loc = lo.Boys(mol, sig_occ).kernel()
sig, star = [], []
for (a, b) in bonds:
    k = int(np.argmax([pop(loc[:, i], (a, b)) for i in range(loc.shape[1])]))
    c = loc[:, k]
    ca = np.where(ao_atom == a, c, 0); cb = np.where(ao_atom == b, c, 0)
    na, nb_ = np.sqrt(ca @ S @ ca), np.sqrt(cb @ S @ cb)
    print('sigma %d-%d: population %.3f on the two atoms' % (a, b, pop(c, (a, b))))
    sig.append(c); star.append(cb / nb_ * na - ca / na * nb_)
Cocc_all = mf.mo_coeff[:, :ndocc + 2]
Cact0 = lowdin(np.hstack((Cpi0, np.column_stack(sig), np.column_stack([proj_out(s, Cocc_all) for s in star]))))
Pc = proj_out(occ, Cact0)
Ccore = lowdin(Pc @ np.linalg.svd(Pc.T @ S @ Pc)[0][:, :ncore])
C0 = np.hstack((Ccore, Cact0))
Cv = proj_out(np.eye(mol.nao), C0)
Cv = lowdin(Cv @ np.linalg.svd(Cv.T @ S @ Cv)[0][:, :mol.nao - C0.shape[1]])

# ---------------------------------------------------------------- clusters: core | one pz per CH2
Cpi, Csig = split_plane(Cact0)
Cpi = lo.PM(mol, Cpi).kernel()
at_pi = [heavy(Cpi[:, i]) for i in range(npi)]
assert sorted(at_pi) == sorted(C_at), at_pi
core_pi = [Cpi[:, at_pi.index(c)] for c in cent]
rad = [Cpi[:, at_pi.index(t)] for t in term]
Cact = np.hstack((np.column_stack(core_pi), Csig, np.column_stack(rad)))
nco = len(cent) + 2 * nb
clusters = [list(range(nco))] + [[nco + i] for i in range(len(term))]
nca, ncb = (nco + 1) // 2, nco // 2                                        # core: TMM (4,3), TME (5,5)
# high spin (Ms = 1): TMM core (4,3) + alpha, alpha, beta; TME core (5,5) + three alpha, one beta
rad_hs = [(1, 0), (1, 0), (0, 1)] if nca != ncb else [(1, 0), (1, 0), (1, 0), (0, 1)]
fspace_hs = [(nca, ncb)] + rad_hs
assert sum(a - b for a, b in fspace_hs) == 2, fspace_hs
rad_ms0 = [[1, 0], [0, 1], [0, 1]] if nca != ncb else [[1, 0], [0, 1], [1, 0], [0, 1]]
fspace_ms0 = [[nca, ncb]] + rad_ms0
assert sum(a - b for a, b in fspace_ms0) == 0, fspace_ms0
print('clusters %s, high-spin %s, Ms = 0 %s' % ([len(c) for c in clusters], fspace_hs, fspace_ms0), flush=True)

cmf = pycmf.CMF(mf)
cmf.set_Cdoc(Ccore)
cmf.set_Cact(Cact, clusters, fspace_hs)
cmf.set_Cvir(Cv)
e_cmf_ci = cmf.cmf_ci()
cmf.verbose = 4
cmf.algorithm = args.algorithm
cmf.chkfile = os.path.join(args.out, 'oocmf_chk.npy')
e_cmf = cmf.kernel()
assert cmf.converged, 'ooCMF not converged'
Cdoc, Cact, Cvir = cmf.Cdoc, cmf.Cact, cmf.Cvir
print('cMF-CI %.8f -> ooCMF %.8f (%.0f s)' % (e_cmf_ci, e_cmf, time.time() - t0), flush=True)
np.save(os.path.join(args.out, 'cmf_orbitals.npy'), cmf.get_mo_coeffs())
cmf.export_fermicg(os.path.join(args.out, 'cmf.npz'))
d = dict(np.load(os.path.join(args.out, 'cmf.npz')))
d['fspace'] = np.array(fspace_ms0)
np.savez(os.path.join(args.out, 'cmf_ms0.npz'), **d)

# ---------------------------------------------------------------- exact reference in these orbitals
C = np.hstack((Cdoc, Cact, Cvir))
ci = mcscf.CASCI(mf, ncas, nelecas)
ci.canonicalization = False
h1, ecore = ci.get_h1eff(C)
h2 = ci.get_h2eff(C)
res = {'geom': args.geom, 'basis': args.basis, 'ncas': ncas, 'nelecas': nelecas, 'ncore': ncore, 'e_cmf': e_cmf,
       'e_cmf_ci': e_cmf_ci, 'oocmf': True, 'clusters': clusters, 'fspace_hs': fspace_hs, 'space': space,
       'partition': 'radicals', 'casci': {}}
rdms = {}
for s in (0, 1):
    nel = (nelecas // 2 + s, nelecas // 2 - s)
    sol = fci.addons.fix_spin_(fci.direct_spin1.FCI(mol), ss=s * (s + 1), shift=0.5)
    sol.conv_tol, sol.max_cycle = 1e-11, 300
    e, civ = sol.kernel(h1, h2, ncas, nel, ecore=ecore)
    ss = fci.spin_op.spin_square(civ, ncas, nel)[0]
    assert abs(ss - s * (s + 1)) < 1e-6, 'CASCI S = %d: <S^2> = %.4f' % (s, ss)
    rdms[s] = fci.direct_spin1.make_rdm12(civ, ncas, nel)
    res['casci'][s] = {'E': e, 'S2': ss}
    print('CASCI(%d,%d) S = %d: E %.10f (%.0f s)' % (nelecas, ncas, s, e, time.time() - t0), flush=True)
scan = pdft.functional_scan(cmf, rdms, FUNCS, verbose=0)
res['J_casci'] = (res['casci'][0]['E'] - res['casci'][1]['E']) / 2 * HA2CM
res['gap_casci_kcal'] = (res['casci'][0]['E'] - res['casci'][1]['E']) * HA2KCAL
res['J_pdft'] = {x: scan[x][1] * HA2CM for x in FUNCS}
res['E_pdft'] = {x: {str(s): scan[x][0][s] for s in (0, 1)} for x in FUNCS}
res['J_wfn_rdm'] = scan['wfn'][1] * HA2CM
assert abs(res['J_wfn_rdm'] - res['J_casci']) < 1e-3, (res['J_wfn_rdm'], res['J_casci'])
json.dump(res, open(os.path.join(args.out, 'exact.json'), 'w'), indent=1, default=float)
print('vertical dE_ST (kcal/mol): CASCI %.3f; PDFT %s; %.0f s' % (res['gap_casci_kcal'], ' '.join(
    '%s %.2f' % (x, 2 * res['J_pdft'][x] / HA2CM * HA2KCAL) for x in FUNCS), time.time() - t0))
