"""
ooCMF: trust-region Newton against Newton + DIIS ('newton-diis') on small systems: iterations, energy evaluations
(CMF-CI solutions), wall time and the final energy (the same minimum must be reached).

    python oocmf_newton_diis.py [--conv-tol-grad 1e-6] [--threads 2]

Systems: stretched N2 with high-spin clusters coupled to M_S = 0 ((3,0)(0,3), as the Cr2 problem), with 2p3p and with
larger 2s2p3s3p clusters, and ethylene from its AOs (the badly conditioned start of test_newton.py).
"""
import argparse, io, re, time
import numpy as np
from pyscf import gto, scf, lib
import pycmf

p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
p.add_argument('--conv-tol-grad', type=float, default=1e-6)
p.add_argument('--threads', type=int, default=None)
p.add_argument('--log', action='store_true', help='print the ooCMF iterations')
args = p.parse_args()
if args.threads:
    lib.num_threads(args.threads)


def n2(labels, fspace, r=2.5):
    mol = gto.M(atom='N 0 0 0; N 0 0 %g' % r, basis='6-31g', spin=6, verbose=0)
    mf = scf.ROHF(mol).run(conv_tol=1e-12)
    def make():
        cmf = pycmf.CMF(mf)
        cmf.set_clusters_from_ao([['0 N ' + x for x in labels], ['1 N ' + x for x in labels]], fspace)
        return cmf
    return make


def ethylene():
    mol = gto.M(atom='C 0 0 0; C 1.34 0 0; H -0.6 0.9 0; H -0.6 -0.9 0; H 1.94 0.9 0; H 1.94 -0.9 0',
                basis='6-31g', verbose=0)
    mf = scf.RHF(mol).density_fit().run(conv_tol=1e-12)
    def make():
        cmf = pycmf.CMF(mf)
        cmf.set_clusters_from_ao([['0 C 2pz', '0 C 3pz'], ['1 C 2pz', '1 C 3pz']], [(1, 1), (1, 1)])
        return cmf
    return make


systems = {
    'N2 2.5 A, (3,0)(0,3), 2p3p clusters': n2(['2p', '3p'], [(3, 0), (0, 3)]),
    'N2 2.5 A, (4,1)(1,4), 2s2p3s3p clusters': n2(['2s', '2p', '3s', '3p'], [(4, 1), (1, 4)]),
    'N2 2.0 A, (4,1)(1,4), 2s2p3s3p clusters': n2(['2s', '2p', '3s', '3p'], [(4, 1), (1, 4)], r=2.0),
    'ethylene, AO start, 2pz3pz clusters': ethylene(),
}

print('%-42s %-12s %6s %6s %8s %18s %10s' % ('system', 'algorithm', 'iter', 'E evals', 'time/s', 'E', '|g|'))
for name, make in systems.items():
    res = {}
    for alg in ('newton', 'newton-diis'):
        cmf = make()
        cmf.algorithm = alg
        cmf.conv_tol_grad = args.conv_tol_grad
        cmf.max_cycle = 300
        cmf.verbose, cmf.stdout = 4, io.StringIO()
        n_ci = [0]
        cmf_ci = cmf.cmf_ci
        def counted(*a, **k):
            n_ci[0] += 1
            return cmf_ci(*a, **k)
        cmf.cmf_ci = counted
        t0 = time.time()
        e = cmf.kernel()
        dt = time.time() - t0
        out = cmf.stdout.getvalue()
        its = [int(x) for x in re.findall(r'ooCMF iter\s+(\d+)', out)]
        nit = max(its) if its else 0
        g = np.linalg.norm(cmf.orbital_gradient()[cmf.rotation_mask()])
        res[alg] = e
        print('%-42s %-12s %6d %6d %8.1f %18.10f %10.2e%s' % (name, alg, nit, n_ci[0], dt, e, g,
                                                               '' if cmf.converged else '  NOT CONVERGED'), flush=True)
        if args.log:
            print('\n'.join(l for l in out.splitlines() if 'ooCMF' in l))
    print('%-42s same minimum: |dE| = %.1e' % ('', abs(res['newton'] - res['newton-diis'])), flush=True)
