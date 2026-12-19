"""
(O2)2 M-saturation test, step 1: orbitals, clusters, cMF, and the exact reference.

Two triplet O2 molecules in the H (D2h, rectangular) geometry: bonds along z, parallel, separated by R along x. The
active space is, with --active pi (default), the pi and pi* orbitals of each O2 (1pu x2, 1pg x2; 6 electrons), (12e, 8o)
in total, one cluster per O2; with --active valence the 2p valence of each O2 (3sg, 1pu x2, 1pg x2, 3su; 8 electrons),
(16e, 12o), in four clusters sigma_A (3sg, 3su; 2e), pi_A (6e), sigma_B, pi_B. (The full TPS space of the valence
choice is ~245k configurations, beyond the dense-Hamiltonian TPS-CI of msat_sweep.jl at large M.) The orbitals are the monomer ROHF orbitals
placed on both molecules and Lowdin-orthogonalized, then (with --oo) optimized by ooCMF on the high-spin reference
(each O2 a triplet, total Ms = 2).

Exact reference in the same orbitals: CASCI in the active space for the lowest S = 0, 1, 2 states, J of H = -2J SA.SB from the
Lande fit, and MC-PDFT of each state for 12 on-top functionals (pycmf.pdft.functional_scan on the CASCI RDMs, checked
against pyscf-forge MC-PDFT for tPBE).

    python prepare.py --out o2d_R3.0 [--R 3.0] [--basis cc-pvdz] [--oo]

Writes <out>/cmf.npz (for msat_sweep.jl), <out>/cmf_orbitals.npy and <out>/exact.json.
"""
import argparse, json, os
import numpy as np
from pyscf import gto, scf, mcscf, fci, mcpdft, lo
import pycmf
from pycmf import pdft

HA2CM = 219474.6313705
FUNCS = ['tLDA', 'ftLDA', 'tPBE', 'ftPBE', 'tBLYP', 'ftBLYP', 'trevPBE', 'ftrevPBE', 'tOPBE', 'tM06L', 'tPBE0', 'MC23']

p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
p.add_argument('--out', default='o2d')
p.add_argument('--R', type=float, default=3.0, help='intermolecular distance (A)')
p.add_argument('--roo', type=float, default=1.2075, help='O-O bond length (A)')
p.add_argument('--basis', default='cc-pvdz')
p.add_argument('--oo', action='store_true', help='optimize the orbitals with ooCMF')
p.add_argument('--active', choices=['pi', 'valence'], default='pi')
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)

h = args.roo / 2
atoms = [('O', (0, 0, -h)), ('O', (0, 0, h)), ('O', (args.R, 0, -h)), ('O', (args.R, 0, h))]
mol = gto.M(atom=atoms, basis=args.basis, spin=4, verbose=0, max_memory=8000)
mf = scf.ROHF(mol).run(conv_tol=1e-10)
print('(O2)2 R = %.2f A, %s, %d AOs; ROHF quintet %.10f' % (args.R, args.basis, mol.nao, mf.e_tot))

# ---------------------------------------------------------------- monomer orbitals on both molecules
mono = gto.M(atom=atoms[:2], basis=args.basis, spin=2, symmetry='D2h', verbose=0)
mmf = scf.ROHF(mono).run(conv_tol=1e-10)
from pyscf import symm
labels = symm.label_orb_symm(mono, mono.irrep_name, mono.symm_orb, mmf.mo_coeff)
nm = mono.nao
order = np.argsort(mmf.mo_energy)


def pick(name, k):
    """index (in mmf.mo_coeff) of the k-th orbital (0-based, by energy) of irrep name"""
    return [i for i in order if labels[i] == name][k]


# D2h with the bond along z: sigma_g = Ag, sigma_u = B1u, pi_u = B2u/B3u, pi_g = B2g/B3g
doc_m = [pick('Ag', 0), pick('B1u', 0), pick('Ag', 1), pick('B1u', 1)]            # 1sg 1su 2sg 2su
sig_m = [pick('Ag', 2), pick('B1u', 2)]                                          # 3sg 3su*
pi_m = [pick('B2u', 0), pick('B3u', 0), pick('B2g', 0), pick('B3g', 0)]          # 1pu 1pg*
print('monomer O2 triplet ROHF %.10f; active orbital energies (Eh): sigma %s, pi %s' % (
    mmf.e_tot, np.round(mmf.mo_energy[sig_m], 4), np.round(mmf.mo_energy[pi_m], 4)))

S = mf.get_ovlp()


def place(cols, shift):
    """monomer MOs `cols` on the molecule whose AOs start at `shift`"""
    C = np.zeros((mol.nao, len(cols)))
    C[shift:shift + nm] = mmf.mo_coeff[:, cols]
    return C


def lowdin(C):
    e, u = np.linalg.eigh(C.T @ S @ C)
    return C @ u @ np.diag(e ** -.5) @ u.T


def project_out(C, Cocc):
    return C - Cocc @ (Cocc.T @ S @ C)


if args.active == 'pi':
    doc_m = doc_m + sig_m[:1]                     # 3sg doubly occupied, 3su* virtual
    blocks = [place(pi_m, 0), place(pi_m, nm)]
    clusters, fspace, nelecas = [[0, 1, 2, 3], [4, 5, 6, 7]], [(4, 2), (4, 2)], 12
else:
    blocks = [place(sig_m, 0), place(pi_m, 0), place(sig_m, nm), place(pi_m, nm)]
    clusters, fspace, nelecas = [[0, 1], [2, 3, 4, 5], [6, 7], [8, 9, 10, 11]], [(1, 1), (4, 2), (1, 1), (4, 2)], 16
Cdoc = lowdin(np.hstack([place(doc_m, 0), place(doc_m, nm)]))
Cact = lowdin(project_out(np.hstack(blocks), Cdoc))
# virtual space: the orthogonal complement of doc + active
Cocc = np.hstack((Cdoc, Cact))
P = np.eye(mol.nao) - Cocc @ Cocc.T @ S
u, sv, vt = np.linalg.svd(P, full_matrices=False)
Cvir = lowdin(u[:, :mol.nao - Cocc.shape[1]])
assert np.allclose(np.hstack((Cocc, Cvir)).T @ S @ np.hstack((Cocc, Cvir)), np.eye(mol.nao), atol=1e-8)

cmf = pycmf.CMF(mf)
cmf.set_Cdoc(Cdoc)
cmf.set_Cact(Cact, clusters, fspace)
cmf.set_Cvir(Cvir)
orbfile = os.path.join(args.out, 'cmf_orbitals.npy')
if args.oo:
    cmf.algorithm = 'newton'
    e_cmf = cmf.kernel()
else:
    e_cmf = cmf.cmf_ci()
np.save(orbfile, cmf.get_mo_coeffs())
cmf.export_fermicg(os.path.join(args.out, 'cmf.npz'))
print('cMF %.10f (%s) -> %s/cmf.npz' % (e_cmf, 'ooCMF' if args.oo else 'monomer orbitals', args.out))

# ---------------------------------------------------------------- exact reference: CASCI in the active space, same orbitals
ncas = Cact.shape[1]
C = np.hstack((cmf.Cfrz, cmf.Cdoc, cmf.Cact, cmf.Cvir))
ncore = cmf.Cfrz.shape[1] + cmf.Cdoc.shape[1]
mc = mcscf.CASCI(mf, ncas, nelecas)
mc.canonicalization = False
mc.verbose = 0
h1, ecore = mc.get_h1eff(C)
h2 = mc.get_h2eff(C)
res = {'R': args.R, 'basis': args.basis, 'oo': args.oo, 'active': args.active, 'ncas': ncas, 'nelecas': nelecas, 'e_cmf': e_cmf, 'casci': {}}
rdms = {}
for s in (0, 1, 2):
    neleca, nelecb = (nelecas // 2 + s, nelecas // 2 - s)
    solver = fci.direct_spin1.FCI(mol)
    solver.conv_tol, solver.max_cycle, solver.max_space = 1e-14, 500, 30
    # lowest state of total spin S: the Ms = S sector, lowest root with <S^2> = S(S+1)
    solver = fci.addons.fix_spin_(solver, ss=s * (s + 1), shift=2.0)
    e, civ = solver.kernel(h1, h2, ncas, (neleca, nelecb), ecore=ecore)
    ss = fci.spin_op.spin_square(civ, ncas, (neleca, nelecb))[0]
    dm1, dm2 = solver.make_rdm12(civ, ncas, (neleca, nelecb))
    rdms[s] = (dm1, dm2)
    res['casci'][s] = {'E': e, 'S2': ss}
    print('CASCI S = %d (Ms = %d): E = %.10f  <S^2> = %.6f' % (s, s, e, ss))

sv = np.array([0, 1, 2.])
A = np.vstack((np.ones(3), -sv * (sv + 1))).T
res['J_casci'] = np.linalg.lstsq(A, [res['casci'][s]['E'] for s in (0, 1, 2)], rcond=None)[0][1] * HA2CM
gaps = [(res['casci'][s]['E'] - res['casci'][s - 1]['E']) * HA2CM for s in (1, 2)]
print('CASCI J = %.4f cm-1 (from the gaps: %.4f, %.4f)' % (res['J_casci'], -gaps[0] / 2, -gaps[1] / 4))

# MC-PDFT on the CASCI states, all functionals (one grid pass per state)
scan = pdft.functional_scan(cmf, rdms, FUNCS)
res['J_pdft'] = {x: scan[x][1] * HA2CM for x in FUNCS}
res['E_pdft'] = {x: {str(s): scan[x][0][s] for s in (0, 1, 2)} for x in FUNCS}
res['J_wfn_rdm'] = scan['wfn'][1] * HA2CM
for x in FUNCS:
    print('  CASCI-PDFT %-9s J = %9.4f cm-1' % (x, res['J_pdft'][x]))
print('  <H> of the CASCI RDMs  J = %9.4f cm-1 (must equal CASCI J)' % res['J_wfn_rdm'])

# check one functional against pyscf-forge MC-PDFT (same orbitals, same states)
chk = {}
for s in (0, 1, 2):
    m = mcpdft.CASCI(mf, 'tPBE', ncas, (nelecas // 2 + s, nelecas // 2 - s))
    m.verbose = 0
    m.canonicalization = False
    m.fcisolver = fci.addons.fix_spin_(fci.direct_spin1.FCI(mol), ss=s * (s + 1), shift=2.0)
    m.fcisolver.conv_tol, m.fcisolver.max_cycle = 1e-14, 500
    m.kernel(mo_coeff=C)
    chk[s] = m.e_tot
print('pyscf-forge MC-PDFT tPBE: %s  vs functional_scan %s  (max diff %.1e Eh)' % (
    np.round([chk[s] for s in (0, 1, 2)], 8), np.round([scan['tPBE'][0][s] for s in (0, 1, 2)], 8),
    max(abs(chk[s] - scan['tPBE'][0][s]) for s in (0, 1, 2))))
res['forge_tPBE'] = {str(s): chk[s] for s in (0, 1, 2)}
json.dump(res, open(os.path.join(args.out, 'exact.json'), 'w'), indent=1, default=float)
print('wrote %s/exact.json' % args.out)
