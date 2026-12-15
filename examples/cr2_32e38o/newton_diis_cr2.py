"""
Cr2 (32e, 38o) ooCMF end phase: trust-region Newton against Newton + DIIS ('newton-diis') from the same orbitals.

Plain Newton reaches |g| ~ 1e-4 on this problem and then converges slowly (actual/predicted ratio ~1.9, |g| barely
decreasing). Both algorithms start here from saved orbitals (e.g. the Newton orbitals of make_integrals.py) and run to
--conv-tol-grad or --max-cycle; iterations, CMF-CI evaluations and wall time are in <out>/newton_diis_<algorithm>.log.

    python newton_diis_cr2.py svp svp/cmf_orbitals_newton_it84.npy --algorithm newton-diis
    python newton_diis_cr2.py svp svp/cmf_orbitals_newton_it84.npy --algorithm newton

Needs <out>/rohf.chk from make_integrals.py (same basis and geometry). The orbitals of each run are saved after every
iteration in <out>/cmf_orbitals_<algorithm>.npy; a rerun continues from them (the DIIS history starts again).
"""
import argparse, os, time
import numpy as np
from pyscf import gto, scf, lib
import pycmf

here = os.path.dirname(os.path.abspath(__file__))
p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
p.add_argument('out', help='directory of make_integrals.py (holds rohf.chk)')
p.add_argument('orbitals', help='start orbitals ([doc, act, vir] .npy, as cmf_orbitals.npy)')
p.add_argument('--algorithm', default='newton-diis', choices=['newton', 'newton-diis'])
p.add_argument('--basis', default='def2-svp')
p.add_argument('--auxbasis', default='def2-universal-jkfit')
p.add_argument('--geometry', default=os.path.join(here, '..', 'data', 'cr2_pantazis.xyz'))
p.add_argument('--conv-tol-grad', type=float, default=1e-5)
p.add_argument('--max-cycle', type=int, default=60)
p.add_argument('--diis-space', type=int, default=6)
p.add_argument('--max-memory', type=int, default=12000, help='MB')
args = p.parse_args()
t0 = time.time()

mol = gto.M(atom=args.geometry, basis=args.basis, charge=3, spin=6, max_memory=args.max_memory, verbose=0)
mf = scf.ROHF(mol).density_fit(auxbasis=args.auxbasis)
mf.__dict__.update(lib.chkfile.load(os.path.join(args.out, 'rohf.chk'), 'scf'))

labels = [['0 Cr 3d', '0 Cr 4d'], ['1 Cr 3d', '1 Cr 4d']] + [['%d O 2p' % i, '%d O 3p' % i] for i in (2, 3, 4)]
fspace = [(5, 2), (2, 5), (3, 3), (3, 3), (3, 3)]
cmf = pycmf.CMF(mf)
cmf.set_clusters_from_ao(labels, fspace, guess='spade')
cmf.algorithm = args.algorithm
cmf.diis_space = args.diis_space
cmf.conv_tol_grad = args.conv_tol_grad
cmf.max_cycle = args.max_cycle
tag = args.algorithm.replace('-', '_')
cmf.chkfile = os.path.join(args.out, 'cmf_orbitals_%s.npy' % tag)
start = cmf.chkfile if os.path.exists(cmf.chkfile) else args.orbitals
cmf.set_mo_coeffs(np.load(start))
cmf.verbose, cmf.stdout = 4, open(os.path.join(args.out, 'newton_diis_%s.log' % tag), 'a')
print('%s from %s' % (args.algorithm, start), flush=True)
e = cmf.kernel()
print('%s: E = %.12f  converged %s  %.0f s' % (args.algorithm, e, cmf.converged, time.time() - t0), flush=True)
