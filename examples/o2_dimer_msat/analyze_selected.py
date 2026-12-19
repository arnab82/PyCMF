"""
(O2)2 M-saturation test with selected TPSCI (selected_sweep.jl): PDFT (12 functionals) on the RDMs of every M and
threshold, and the errors against the exact reference of prepare.py.

    python analyze_selected.py <out> <sweepdir>     # <out>/exact.json, <out>/cmf_orbitals.npy, <sweepdir>/M*/rdms_t*.npz

Writes <sweepdir>/sel.json: for each M and threshold, ncfg, energies, PT2, <S^2>, J(var), J(var+PT2) and
J(TPSCI-PDFT) of each functional (Lande fit over S = 0, 1, 2; roots assigned to S by <S^2>), plus the exact values.
"""
import glob, json, os, sys
import numpy as np
from pyscf import gto, scf
import pycmf
from pycmf import pdft

HA2CM = 219474.6313705
FUNCS = ['tLDA', 'ftLDA', 'tPBE', 'ftPBE', 'tBLYP', 'ftBLYP', 'trevPBE', 'ftrevPBE', 'tOPBE', 'tM06L', 'tPBE0', 'MC23']
out, sweep = sys.argv[1], sys.argv[2]
ex = json.load(open(os.path.join(out, 'exact.json')))
h = 1.2075 / 2
R = ex['R']
mol = gto.M(atom=[('O', (0, 0, -h)), ('O', (0, 0, h)), ('O', (R, 0, -h)), ('O', (R, 0, h))], basis=ex['basis'], spin=4,
            verbose=0, max_memory=8000)
mf = scf.ROHF(mol).run(conv_tol=1e-10)
C = np.load(os.path.join(out, 'cmf_orbitals.npy'))
ncas, nelecas = ex['ncas'], ex['nelecas']
ndoc = (mol.nelectron - nelecas) // 2
assert ex['active'] == 'pi'
cmf = pycmf.CMF(mf)
cmf.set_Cdoc(C[:, :ndoc])
cmf.set_Cact(C[:, ndoc:ndoc + ncas], [[0, 1, 2, 3], [4, 5, 6, 7]], [(4, 2), (4, 2)])
cmf.set_Cvir(C[:, ndoc + ncas:])

sv = np.array([0, 1, 2.])
A = np.vstack((np.ones(3), -sv * (sv + 1))).T
jfit = lambda e: np.linalg.lstsq(A, np.asarray(e), rcond=None)[0][1] * HA2CM

old = {}
fout = os.path.join(sweep, 'sel.json')
if os.path.exists(fout):
    old = {(r['M'], r['t']): r for r in json.load(open(fout))['rows']}
rows = []
for f in sorted(glob.glob(os.path.join(sweep, 'M*', 'rdms_t*.npz'))):
    d = np.load(f)
    M, t = int(d['M'][0]), int(f[-6:-4])
    if (M, t) in old:
        rows.append(old[(M, t)]); continue
    S = np.rint((np.sqrt(1 + 4 * np.maximum(d['s2'], 0)) - 1) / 2).astype(int)
    if sorted(S) != [0, 1, 2]:
        print('skip %s: S = %s' % (f, S)); continue
    idx = [int(np.where(S == s)[0][0]) for s in (0, 1, 2)]
    E, E2 = d['energies'][idx], d['e2a'][idx]
    # TPSChem G[p,q,r,s] = <p'q'sr> -> PySCF dm2[p,q,r,s] = <p'r'sq>
    rdms = {s: (d['dm1'][:, :, i], d['dm2'][:, :, :, :, i].transpose(0, 2, 1, 3)) for s, i in zip((0, 1, 2), idx)}
    scan = pdft.functional_scan(cmf, rdms, FUNCS, verbose=0)
    row = {'M': M, 't': t, 'thresh': float(d['thresh'][0]), 'ncfg': int(d['ncfg'][0]), 'E': E.tolist(),
           'E2': E2.tolist(), 'S2': d['s2'][idx].tolist(), 'J_var': jfit(E), 'J_pt2': jfit(E + E2),
           'J_wfn_rdm': scan['wfn'][1] * HA2CM, 'J_pdft': {x: scan[x][1] * HA2CM for x in FUNCS},
           'E_pdft': {x: [scan[x][0][s] for s in (0, 1, 2)] for x in FUNCS}}
    rows.append(row)
    print('M = %2d t%02d %.0e ncfg %4d  J var %8.3f  +PT2 %8.3f (exact %.3f)  tPBE %8.3f (exact %.3f)  max |dJ| PDFT %.3f' % (
        M, t, row['thresh'], row['ncfg'], row['J_var'], row['J_pt2'], ex['J_casci'], row['J_pdft']['tPBE'],
        ex['J_pdft']['tPBE'], max(abs(row['J_pdft'][x] - ex['J_pdft'][x]) for x in FUNCS)), flush=True)
    json.dump({'exact': ex, 'rows': rows}, open(fout, 'w'), indent=1)
json.dump({'exact': ex, 'rows': rows}, open(fout, 'w'), indent=1)
print('wrote', fout)
