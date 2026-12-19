"""
(O2)2 M-saturation test, step 3: PDFT on the TPS-CI states of every M (msat_sweep.jl) for 12 on-top functionals, and
the errors against the exact reference (prepare.py: CASCI and CASCI-PDFT in the same orbitals).

    python analyze.py <out>          # reads <out>/exact.json, <out>/cmf_orbitals.npy, <out>/sweep/M*.npz

Writes <out>/msat.json: for each M the number of TPS configurations, TPS-CI energies and <S^2> of S = 0, 1, 2, J of
H = -2J SA.SB (Lande fit over S = 0, 1, 2) from TPS-CI and from TPS-CI-PDFT of each functional, and the exact values.
"""
import glob, json, os, sys
import numpy as np
from pyscf import gto, scf
import pycmf
from pycmf import pdft

HA2CM = 219474.6313705
FUNCS = ['tLDA', 'ftLDA', 'tPBE', 'ftPBE', 'tBLYP', 'ftBLYP', 'trevPBE', 'ftrevPBE', 'tOPBE', 'tM06L', 'tPBE0', 'MC23']
out = sys.argv[1]
ex = json.load(open(os.path.join(out, 'exact.json')))

h = 1.2075 / 2
R = ex['R']
mol = gto.M(atom=[('O', (0, 0, -h)), ('O', (0, 0, h)), ('O', (R, 0, -h)), ('O', (R, 0, h))], basis=ex['basis'], spin=4,
            verbose=0, max_memory=8000)
mf = scf.ROHF(mol).run(conv_tol=1e-10)
C = np.load(os.path.join(out, 'cmf_orbitals.npy'))
ncas, nelecas = ex['ncas'], ex['nelecas']
ndoc = (mol.nelectron - nelecas) // 2
if ex['active'] == 'pi':
    clusters, fspace = [[0, 1, 2, 3], [4, 5, 6, 7]], [(4, 2), (4, 2)]
else:
    clusters, fspace = [[0, 1], [2, 3, 4, 5], [6, 7], [8, 9, 10, 11]], [(1, 1), (4, 2), (1, 1), (4, 2)]
cmf = pycmf.CMF(mf)
cmf.set_Cdoc(C[:, :ndoc])
cmf.set_Cact(C[:, ndoc:ndoc + ncas], clusters, fspace)
cmf.set_Cvir(C[:, ndoc + ncas:])

sv = np.array([0, 1, 2.])
A = np.vstack((np.ones(3), -sv * (sv + 1))).T
jfit = lambda e: np.linalg.lstsq(A, np.asarray(e), rcond=None)[0][1] * HA2CM

rows = []
for f in sorted(glob.glob(os.path.join(out, 'sweep', 'M*.npz'))):
    d = np.load(f)
    M = int(d['M'][0])
    # TPSChem G[p,q,r,s] = <p'q'sr> -> PySCF dm2[p,q,r,s] = <p'r'sq>
    rdms = {s: (d['dm1'][:, :, s], d['dm2'][:, :, :, :, s].transpose(0, 2, 1, 3)) for s in (0, 1, 2)}
    scan = pdft.functional_scan(cmf, rdms, FUNCS, verbose=0)
    row = {'M': M, 'dim': d['dim'].tolist(), 'E': d['energies'].tolist(), 'S2': d['s2'].tolist(),
           'J_tpsci': jfit(d['energies']), 'J_wfn_rdm': scan['wfn'][1] * HA2CM,
           'J_pdft': {x: scan[x][1] * HA2CM for x in FUNCS},
           'E_pdft': {x: [scan[x][0][s] for s in (0, 1, 2)] for x in FUNCS}}
    rows.append(row)
    print('M = %2d  dims %-16s  J(TPS-CI) %9.4f (exact %9.4f)  tPBE %9.4f (exact %9.4f)  max |dJ| PDFT %.4f' % (
        M, row['dim'], row['J_tpsci'], ex['J_casci'], row['J_pdft']['tPBE'], ex['J_pdft']['tPBE'],
        max(abs(row['J_pdft'][x] - ex['J_pdft'][x]) for x in FUNCS)))
json.dump({'exact': ex, 'sweep': rows}, open(os.path.join(out, 'msat.json'), 'w'), indent=1)
print('wrote %s/msat.json' % out)
