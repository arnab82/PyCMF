"""
Benzynes (o-, m-, p-C6H4) in a two-cluster active space for TPSCI: (8e, 8o) =

    sigma = the two sigma radical orbitals of the dehydro carbons   2e in 2o
    pi    = the six ring C 2pz orbitals                              6e in 6o

At one geometry (CASSCF(8,8) optimum of the singlet or the triplet, diradical_gap.py --mol obz|mbz|pbz): SA-CASSCF(8,8)
over the lowest singlet and triplet (equal weights) from diradical_gap.active_guess, the active space split into the
in-plane (sigma) and out-of-plane (pi) blocks; optionally (--oocmf) all orbitals reoptimized by ooCMF of the high-spin
product state. Then the exact reference in these orbitals, CASCI(8,8) of S = 0 and S = 1 and MC-PDFT (12 functionals),
and the integrals for TPSChem (cmf.npz, and cmf_ms0.npz with the Ms = 0 Fock sector sigma (1,1), pi (3,3)).

    python bz_cluster.py --geom obz/geom_S.xyz --out obz/cl_S [--oocmf] [--basis cc-pvdz]

Writes the same files as xyl_cluster.py (exact.json also records the clusters, for xyl_analyze.py).
"""
import argparse, json, os, time
import numpy as np
from pyscf import gto, scf, mcscf, fci, lo
from pyscf.mcscf import avas
import pycmf
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bz_common import active_guess
from pycmf import pdft

HA2CM, HA2KCAL = 219474.6313705, 627.5094740631
FUNCS = ['tLDA', 'ftLDA', 'tPBE', 'ftPBE', 'tBLYP', 'ftBLYP', 'trevPBE', 'ftrevPBE', 'tOPBE', 'tM06L', 'tPBE0', 'MC23']

p = argparse.ArgumentParser()
p.add_argument('--geom', required=True)
p.add_argument('--out', required=True)
p.add_argument('--basis', default='cc-pvdz')
p.add_argument('--oocmf', action='store_true')
p.add_argument('--sa', action='store_true', help='with --oocmf: optimize the average of the triplet (sigma (2,0)) and '
               'singlet (sigma (1,1), its singlet root) cMF product states, equal weights')
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)
t0 = time.time()
mol = gto.M(atom=args.geom, basis=args.basis, spin=2, verbose=0, max_memory=12000)
mf = scf.ROHF(mol).run(conv_tol=1e-10)
S = mf.get_ovlp()
ao_atom = np.array([b[0] for b in mol.ao_labels(fmt=False)])
pop = lambda c, a: float(c[ao_atom == a] @ (S @ c)[ao_atom == a])
ncas, nelecas = 8, 8
mo0 = active_guess(mf, ncas)
ncore = (mol.nelectron - nelecas) // 2


def solver(s):
    sol = fci.addons.fix_spin_(fci.direct_spin1.FCI(mol), ss=s * (s + 1), shift=1.0)
    sol.nelec = (nelecas // 2 + s, nelecas // 2 - s)
    sol.spin = 2 * s
    sol.conv_tol, sol.max_cycle = 1e-10, 300
    return sol


mc = mcscf.CASSCF(mf, ncas, nelecas)
mc.verbose = 0
mcscf.addons.state_average_mix_(mc, [solver(0), solver(1)], [0.5, 0.5])
mc.conv_tol = 1e-10
mc.kernel(mo0)
assert mc.converged
mo, e_sa = mc.mo_coeff, mc.e_tot
print('SA-CASSCF(8,8): E(av) %.8f (%.0f s)' % (e_sa, time.time() - t0), flush=True)

Ca = mo[:, ncore:ncore + ncas]
pz = [i for i, l in enumerate(mol.ao_labels()) if 'pz' in l]
Z = Ca.T @ S[:, pz] @ np.linalg.pinv(S[np.ix_(pz, pz)]) @ S[pz, :] @ Ca
w, v = np.linalg.eigh((Z + Z.T) / 2)
print('plane split: sigma weights <= %.4f, pi weights >= %.4f' % (w[:2].max(), w[2:].min()))
assert w[:2].max() < 1e-3 and w[2:].min() > 0.99
Cact = Ca @ v                                    # [sigma(2), pi(6)]
Cdoc, Cvir = mo[:, :ncore], mo[:, ncore + ncas:]
clusters = [[0, 1], [2, 3, 4, 5, 6, 7]]
fspace_hs = [(2, 0), (3, 3)]
cmf = pycmf.CMF(mf)
cmf.set_Cdoc(Cdoc)
cmf.set_Cact(Cact, clusters, fspace_hs)
cmf.set_Cvir(Cvir)
e_cmf = e_cmf_ci = cmf.cmf_ci()
if args.oocmf:
    cmf.verbose = 4
    if args.sa:
        cmf.state_average_([fspace_hs, [(1, 1), (3, 3)]], [0.5, 0.5], ss=[[2, None], [0, None]])
    e_cmf = cmf.kernel()
    assert cmf.converged, 'ooCMF not converged'
    Cdoc, Cact, Cvir = cmf.Cdoc, cmf.Cact, cmf.Cvir
    if args.sa:
        print('SA-ooCMF state energies %s' % np.round(cmf.e_states, 8))
        cmf.select_state(0)
print('cMF-CI %.8f; final cMF %.8f (ooCMF %s)' % (e_cmf_ci, e_cmf, args.oocmf), flush=True)
np.save(os.path.join(args.out, 'cmf_orbitals.npy'), cmf.get_mo_coeffs())
cmf.export_fermicg(os.path.join(args.out, 'cmf.npz'))
d = dict(np.load(os.path.join(args.out, 'cmf.npz')))
d['fspace'] = np.array([[1, 1], [3, 3]])
np.savez(os.path.join(args.out, 'cmf_ms0.npz'), **d)

C = np.hstack((Cdoc, Cact, Cvir))
ci = mcscf.CASCI(mf, ncas, nelecas)
ci.canonicalization = False
h1, ecore = ci.get_h1eff(C)
h2 = ci.get_h2eff(C)
res = {'geom': args.geom, 'basis': args.basis, 'ncas': ncas, 'nelecas': nelecas, 'ncore': ncore, 'e_cmf': e_cmf,
       'e_cmf_ci': e_cmf_ci, 'oocmf': args.oocmf, 'sa_oocmf': args.sa, 'sa_casscf': e_sa, 'clusters': clusters, 'fspace_hs': fspace_hs,
       'space': 'sigma2+pi6(8e,8o)', 'casci': {}}
rdms = {}
for s in (0, 1):
    nel = (nelecas // 2 + s, nelecas // 2 - s)
    sol = fci.direct_spin0.FCI(mol) if s == 0 else fci.direct_spin1.FCI(mol)
    sol.conv_tol, sol.max_cycle = 1e-12, 300
    e, civ = sol.kernel(h1, h2, ncas, nel, ecore=ecore)
    ss = fci.spin_op.spin_square(civ, ncas, nel)[0]
    assert abs(ss - s * (s + 1)) < 1e-6, 'CASCI S = %d: <S^2> = %.4f' % (s, ss)
    rdms[s] = sol.make_rdm12(civ, ncas, nel)
    res['casci'][s] = {'E': e, 'S2': ss}
    print('CASCI(8,8) S = %d: E %.10f' % (s, e))
scan = pdft.functional_scan(cmf, rdms, FUNCS, verbose=0)
res['J_casci'] = (res['casci'][0]['E'] - res['casci'][1]['E']) / 2 * HA2CM
res['gap_casci_kcal'] = (res['casci'][0]['E'] - res['casci'][1]['E']) * HA2KCAL
res['J_pdft'] = {x: scan[x][1] * HA2CM for x in FUNCS}
res['E_pdft'] = {x: {str(s): scan[x][0][s] for s in (0, 1)} for x in FUNCS}
res['J_wfn_rdm'] = scan['wfn'][1] * HA2CM
assert abs(res['J_wfn_rdm'] - res['J_casci']) < 1e-4
json.dump(res, open(os.path.join(args.out, 'exact.json'), 'w'), indent=1, default=float)
print('vertical dE_ST (kcal/mol): CASCI %.3f; PDFT %s; %.0f s' % (res['gap_casci_kcal'], ' '.join(
    '%s %.2f' % (x, 2 * res['J_pdft'][x] / HA2CM * HA2KCAL) for x in FUNCS), time.time() - t0))
