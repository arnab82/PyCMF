"""
(O2)2 reference beyond the active space: SA-CASSCF(12e,8o) over the lowest S = 0, 1, 2 states, SC-NEVPT2 of each
state, and MC-PDFT (12 on-top functionals) on the same SA-CASSCF states, for a list of R and basis sets.
J of H = -2J SA.SB from the Lande fit over S = 0, 1, 2. Same H geometry and pi active space as prepare.py; the
starting orbitals are the monomer ROHF orbitals placed on both O2.

    python nevpt2_ref.py --out nevpt2_ref.json [--R 2.8 3.0 3.2 3.4 3.6] [--basis cc-pvdz aug-cc-pvtz]
"""
import argparse, json, os, time
import numpy as np
from pyscf import gto, scf, mcscf, fci, mrpt, symm
import pycmf
from pycmf import pdft

HA2CM = 219474.6313705
FUNCS = ['tLDA', 'ftLDA', 'tPBE', 'ftPBE', 'tBLYP', 'ftBLYP', 'trevPBE', 'ftrevPBE', 'tOPBE', 'tM06L', 'tPBE0', 'MC23']
p = argparse.ArgumentParser()
p.add_argument('--out', default='nevpt2_ref.json')
p.add_argument('--R', type=float, nargs='+', default=[2.8, 3.0, 3.2, 3.4, 3.6])
p.add_argument('--basis', nargs='+', default=['cc-pvdz', 'aug-cc-pvtz'])
p.add_argument('--roo', type=float, default=1.2075)
p.add_argument('--mem', type=int, default=12000)
args = p.parse_args()
ncas, nelecas = 8, 12
sv = np.array([0, 1, 2.])
A = np.vstack((np.ones(3), -sv * (sv + 1))).T
jfit = lambda e: float(np.linalg.lstsq(A, np.asarray(e), rcond=None)[0][1] * HA2CM)


def start_orbitals(mol, mf, basis, h):
    """monomer ROHF orbitals on both O2, Lowdin-orthogonalized: doc (1sg 1su 2sg 2su 3sg), pi (1pu 1pg*), virtuals"""
    mono = gto.M(atom=[('O', (0, 0, -h)), ('O', (0, 0, h))], basis=basis, spin=2, symmetry='D2h', verbose=0)
    mmf = scf.ROHF(mono).run(conv_tol=1e-10)
    lab = symm.label_orb_symm(mono, mono.irrep_name, mono.symm_orb, mmf.mo_coeff)
    order = np.argsort(mmf.mo_energy)
    pick = lambda name, k: [i for i in order if lab[i] == name][k]
    doc_m = [pick('Ag', 0), pick('B1u', 0), pick('Ag', 1), pick('B1u', 1), pick('Ag', 2)]
    pi_m = [pick('B2u', 0), pick('B3u', 0), pick('B2g', 0), pick('B3g', 0)]
    S, nm = mf.get_ovlp(), mono.nao

    def place(cols, shift):
        C = np.zeros((mol.nao, len(cols))); C[shift:shift + nm] = mmf.mo_coeff[:, cols]; return C

    def lowdin(C):
        e, u = np.linalg.eigh(C.T @ S @ C); return C @ u @ np.diag(e ** -.5) @ u.T
    Cdoc = lowdin(np.hstack([place(doc_m, 0), place(doc_m, nm)]))
    Cact = np.hstack([place(pi_m, 0), place(pi_m, nm)])
    Cact = lowdin(Cact - Cdoc @ (Cdoc.T @ S @ Cact))
    Cocc = np.hstack((Cdoc, Cact))
    u = np.linalg.svd(np.eye(mol.nao) - Cocc @ Cocc.T @ S, full_matrices=False)[0]
    Cvir = lowdin(u[:, :mol.nao - Cocc.shape[1]])
    return np.hstack((Cdoc, Cact, Cvir)), Cdoc.shape[1]


def spin_solver(mol, s):
    sol = fci.addons.fix_spin_(fci.direct_spin1.FCI(mol), ss=s * (s + 1), shift=2.0)
    sol.nelec = (nelecas // 2 + s, nelecas // 2 - s)
    sol.spin = 2 * s
    sol.conv_tol, sol.max_cycle, sol.max_space = 1e-12, 500, 30
    return sol


res = json.load(open(args.out)) if os.path.exists(args.out) else []
done = {(r['basis'], r['R']) for r in res}
for basis in args.basis:
    for R in args.R:
        if (basis, R) in done:
            continue
        t0 = time.time()
        h = args.roo / 2
        mol = gto.M(atom=[('O', (0, 0, -h)), ('O', (0, 0, h)), ('O', (R, 0, -h)), ('O', (R, 0, h))], basis=basis, spin=4,
                    verbose=0, max_memory=args.mem)
        mf = scf.ROHF(mol).run(conv_tol=1e-10)
        C0, ncore = start_orbitals(mol, mf, basis, h)
        # SA-CASSCF over the lowest singlet, triplet and quintet (equal weights)
        mc = mcscf.CASSCF(mf, ncas, nelecas)
        mc.verbose = 0
        mcscf.addons.state_average_mix_(mc, [spin_solver(mol, s) for s in (0, 1, 2)], [1 / 3] * 3)
        mc.conv_tol = 1e-10
        mc.kernel(C0)
        mo = mc.mo_coeff
        row = {'basis': basis, 'R': R, 'nao': mol.nao, 'sa_converged': bool(mc.converged), 'casci': {}, 'nevpt2': {}}
        rdms = {}
        for s in (0, 1, 2):
            ci = mcscf.CASCI(mf, ncas, (nelecas // 2 + s, nelecas // 2 - s))
            ci.fcisolver = spin_solver(mol, s)
            ci.verbose = 0
            ci.kernel(mo)                      # canonicalizes core and virtual orbitals for NEVPT2
            ss = fci.spin_op.spin_square(ci.ci, ncas, ci.nelecas)[0]
            e2 = mrpt.NEVPT(ci).kernel()
            rdms[s] = ci.fcisolver.make_rdm12(ci.ci, ncas, ci.nelecas)
            row['casci'][s] = {'E': ci.e_tot, 'S2': ss}
            row['nevpt2'][s] = {'E2': e2, 'E': ci.e_tot + e2}
            cas_mo = ci.mo_coeff
        # MC-PDFT on the SA-CASSCF states (pycmf functional_scan: the core/active/virtual blocks of the orbitals)
        cmf = pycmf.CMF(mf)
        cmf.set_Cdoc(cas_mo[:, :ncore])
        cmf.set_Cact(cas_mo[:, ncore:ncore + ncas], [[0, 1, 2, 3], [4, 5, 6, 7]], [(4, 2), (4, 2)])
        cmf.set_Cvir(cas_mo[:, ncore + ncas:])
        scan = pdft.functional_scan(cmf, rdms, FUNCS, verbose=0)
        row['J_casci'] = jfit([row['casci'][s]['E'] for s in (0, 1, 2)])
        row['J_nevpt2'] = jfit([row['nevpt2'][s]['E'] for s in (0, 1, 2)])
        row['J_wfn_rdm'] = scan['wfn'][1] * HA2CM
        row['J_pdft'] = {x: scan[x][1] * HA2CM for x in FUNCS}
        row['time'] = time.time() - t0
        res.append(row)
        json.dump(res, open(args.out, 'w'), indent=1, default=float)
        print('%-11s R = %.2f (%3d AOs, SA conv %s, %4.0f s): <S^2> %s  J CASSCF %8.3f  NEVPT2 %8.3f  tPBE %8.3f  tPBE0 %8.3f  MC23 %8.3f  (PDFT %.1f to %.1f)' % (
            basis, R, mol.nao, mc.converged, row['time'], [round(float(row['casci'][s]['S2']), 3) for s in (0, 1, 2)],
            row['J_casci'], row['J_nevpt2'], row['J_pdft']['tPBE'], row['J_pdft']['tPBE0'], row['J_pdft']['MC23'],
            min(row['J_pdft'].values()), max(row['J_pdft'].values())), flush=True)
