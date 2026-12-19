"""
Singlet-triplet gaps of organic diradicals against experiment (negative-ion photoelectron spectroscopy): CASSCF
geometry of each state, then at each geometry CASSCF, SC-NEVPT2 and MC-PDFT with 12 on-top functionals. The active
space is the pi system from AVAS (C 2pz, molecule in the xy plane). Adiabatic gap dE_ST = E(S) - E(T) (positive:
triplet ground state); J of H = -2J S_A.S_B is dE_ST / 2. Zero-point energies are not included.

    python diradical_gap.py --mol mxyl --out mxyl [--basis cc-pvdz] [--opt-basis cc-pvdz]

Writes <out>/geom_S.xyz, <out>/geom_T.xyz (CASSCF optima) and <out>/gap_<basis>.json.
"""
import argparse, json, os, time
import numpy as np
from pyscf import gto, scf, mcscf, fci, mrpt, mcpdft, lib
from pyscf.mcscf import avas
from pyscf.geomopt.geometric_solver import optimize

HA2CM, HA2KCAL = 219474.6313705, 627.5094740631
FUNCS = ['tLDA', 'ftLDA', 'tPBE', 'ftPBE', 'tBLYP', 'ftBLYP', 'trevPBE', 'ftrevPBE', 'tOPBE', 'tM06L', 'tPBE0', 'MC23']
EXP = {'mxyl': (9.6, 0.2, 'm-xylylene, triplet ground state; Wenthold, Kim, Lineberger, JACS 1997')}


def guess(name):
    """starting geometry in the xy plane (Angstrom)"""
    if name == 'mxyl':
        ang = np.radians([90, 30, -30, -90, -150, 150])          # ring C1..C6; CH2 on C1 and C3 (meta)
        ring = [(1.40 * np.cos(a), 1.40 * np.sin(a)) for a in ang]
        atoms = [('C', (x, y, 0)) for x, y in ring]
        for i, a in enumerate(ang):
            u = np.array([np.cos(a), np.sin(a)])
            if i in (0, 2):                                     # exocyclic CH2
                c = 1.40 * u + 1.40 * u
                atoms.append(('C', (*c, 0)))
                perp = np.array([-u[1], u[0]])
                for sgn in (1, -1):
                    hpos = c + 1.08 * (0.5 * u + sgn * 0.866 * perp)
                    atoms.append(('H', (*hpos, 0)))
            else:
                atoms.append(('H', (*(1.40 * u + 1.08 * u), 0)))
        return atoms, 8, 8
    raise ValueError(name)


def build(atoms, basis, spin):
    return gto.M(atom=atoms, basis=basis, spin=spin, verbose=0, max_memory=12000)


def casscf(mol, ncas, nelecas, spin):
    """state-specific CASSCF of the lowest state of spin S = spin/2, from AVAS pi orbitals of the triplet ROHF"""
    mft = scf.ROHF(build(mol.atom, mol.basis, 2)).run(conv_tol=1e-10)
    _, _, mo = avas.avas(mft, ['C 2pz'], canonicalize=False, verbose=0)
    mfs = mft if spin == 2 else scf.RHF(mol).run(conv_tol=1e-10)
    s = spin // 2
    mc = mcscf.CASSCF(mfs, ncas, (nelecas // 2 + s, nelecas // 2 - s))
    # spin penalty; the CASCI below restarts from this CI vector, else in Ms = 0 the solver can land on the Ms = 0
    # component of the triplet ground state (or a mixture), far from the singlet
    mc.fcisolver = fci.addons.fix_spin_(fci.direct_spin1.FCI(mol), ss=s * (s + 1), shift=1.0)
    mc.fcisolver.conv_tol = 1e-11
    mc.conv_tol, mc.verbose = 1e-10, 0
    mc.kernel(mo)
    return mfs, mc


p = argparse.ArgumentParser()
p.add_argument('--mol', default='mxyl')
p.add_argument('--out', default=None)
p.add_argument('--basis', nargs='+', default=['cc-pvdz'])
p.add_argument('--opt-basis', default='cc-pvdz')
p.add_argument('--states', nargs='+', default=['T', 'S'], help='geometries to optimize in this run (run T and S in parallel)')
p.add_argument('--opt-only', action='store_true')
args = p.parse_args()
out = args.out or args.mol
os.makedirs(out, exist_ok=True)
atoms0, ncas, nelecas = guess(args.mol)

# ---------------------------------------------------------------- CASSCF geometries of the singlet and the triplet
geoms = {}
for tag, spin in (('T', 2), ('S', 0)):
    f = os.path.join(out, 'geom_%s.xyz' % tag)
    if tag not in args.states and not os.path.exists(f):
        continue
    if os.path.exists(f):
        geoms[tag] = f; continue
    t0 = time.time()
    mol = build(atoms0, args.opt_basis, spin)
    mf, mc = casscf(mol, ncas, nelecas, spin)
    e0 = mc.e_tot
    mol_eq = optimize(mc, maxsteps=100)
    mol_eq.tofile(f, format='xyz')
    geoms[tag] = f
    print('%s CASSCF(%de,%do)/%s geometry: E %.8f -> %s (%.0f s)' % (tag, nelecas, ncas, args.opt_basis, e0, f, time.time() - t0), flush=True)

# ---------------------------------------------------------------- energies at the two geometries
if args.opt_only or len(geoms) < 2:
    raise SystemExit
for basis in args.basis:
    res = {'mol': args.mol, 'basis': basis, 'opt_basis': args.opt_basis, 'ncas': ncas, 'nelecas': nelecas,
           'exp_kcal': EXP.get(args.mol), 'E': {}}
    for tag, spin in (('T', 2), ('S', 0)):
        t0 = time.time()
        mol = gto.M(atom=geoms[tag], basis=basis, spin=spin, verbose=0, max_memory=12000)
        mf, mc = casscf(mol, ncas, nelecas, spin)
        s = spin // 2
        ss = fci.spin_op.spin_square(mc.ci, ncas, mc.nelecas)[0]
        ci = mcscf.CASCI(mf, ncas, mc.nelecas)
        ci.fcisolver = mc.fcisolver
        ci.verbose = 0
        ci.kernel(mc.mo_coeff, ci0=mc.ci)            # canonical core/virtuals for NEVPT2
        assert abs(ci.e_tot - mc.e_tot) < 1e-7, 'CASCI %.8f differs from CASSCF %.8f' % (ci.e_tot, mc.e_tot)
        e2 = mrpt.NEVPT(ci).kernel()
        pd = mcpdft.CASSCF(mf, 'tPBE', ncas, mc.nelecas)
        pd.fcisolver = mc.fcisolver
        pd.verbose = 0
        pd.mo_coeff, pd.ci = mc.mo_coeff, mc.ci
        e_pdft = {}
        for x in FUNCS:
            e_pdft[x] = float(pd.compute_pdft_energy_(otxc=x, dump_chk=False)[0])
        res['E'][tag] = {'casscf': mc.e_tot, 'S2': ss, 'nevpt2': ci.e_tot + e2, 'casci_check': ci.e_tot, 'pdft': e_pdft}
        print('%s %-11s %s: CASSCF %.8f <S^2> %.3f NEVPT2 %.8f tPBE %.8f (%.0f s)' % (
            args.mol, basis, tag, mc.e_tot, ss, ci.e_tot + e2, e_pdft['tPBE'], time.time() - t0), flush=True)
    gap = lambda key, x=None: ((res['E']['S'][key][x] - res['E']['T'][key][x]) if x else
                               (res['E']['S'][key] - res['E']['T'][key])) * HA2KCAL
    res['gap_kcal'] = {'CASSCF': gap('casscf'), 'NEVPT2': gap('nevpt2'), **{x: gap('pdft', x) for x in FUNCS}}
    res['J_cm'] = {k: v / HA2KCAL * HA2CM / 2 for k, v in res['gap_kcal'].items()}
    json.dump(res, open(os.path.join(out, 'gap_%s.json' % basis), 'w'), indent=1, default=float)
    ex = EXP.get(args.mol)
    print('%s %s adiabatic dE_ST (kcal/mol)%s:' % (args.mol, basis, ' (exp %.1f +- %.1f)' % ex[:2] if ex else ''))
    for k, v in res['gap_kcal'].items():
        print('   %-9s %7.2f%s' % (k, v, '   error %+.2f' % (v - ex[0]) if ex else ''))
