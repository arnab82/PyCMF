"""
m-xylylene TPSCI scans (selected_sweep.jl on <out>/cmf_ms0.npz): PDFT (12 functionals) on the RDMs of every M and
threshold, against the exact CASCI(12,12) and CASCI-PDFT of xyl_cluster.py in the same orbitals.

    python xyl_analyze.py <out> <sweepdir>     # <out>/exact.json, <out>/cmf_orbitals.npy; <sweepdir>/M*/rdms_t*.npz

Writes <sweepdir>/sel.json: for each M and threshold, ncfg, E and PT2 of S = 0 and S = 1, J = dE_ST / 2 (cm-1) from
TPSCI (var), TPSCI+PT2 and TPSCI-PDFT of each functional, and the exact values.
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
mol = gto.M(atom=ex['geom'], basis=ex['basis'], spin=2, verbose=0, max_memory=12000)
mf = scf.ROHF(mol).run(conv_tol=1e-10)
C = np.load(os.path.join(out, 'cmf_orbitals.npy'))
nc, na = int(ex['ncore']), int(ex['ncas'])
cmf = pycmf.CMF(mf)
cmf.set_Cdoc(C[:, :nc])
cmf.set_Cact(C[:, nc:nc + na], ex.get('clusters', [[0, 1, 2], [3, 4, 5, 6, 7, 8], [9, 10, 11]]),
             [tuple(f) for f in ex.get('fspace_hs', [(2, 1), (3, 3), (2, 1)])])
cmf.set_Cvir(C[:, nc + na:])
jgap = lambda e0, e1: (e0 - e1) / 2 * HA2CM

fout = os.path.join(sweep, 'sel.json')
old = {(r['M'], r['t']): r for r in json.load(open(fout))['rows']} if os.path.exists(fout) else {}
rows = []
for f in sorted(glob.glob(os.path.join(sweep, 'M*', 'rdms_t*.npz'))):
    d = np.load(f)
    M, t = int(d['M'][0]), int(f[-6:-4])
    if (M, t) in old:
        rows.append(old[(M, t)]); continue
    S = np.rint((np.sqrt(1 + 4 * np.maximum(d['s2'], 0)) - 1) / 2).astype(int)
    if sorted(S) != [0, 1]:
        print('skip %s: S = %s' % (f, S)); continue
    idx = [int(np.where(S == s)[0][0]) for s in (0, 1)]
    E, E2 = d['energies'][idx], d['e2a'][idx]
    rdms = {s: (d['dm1'][:, :, i], d['dm2'][:, :, :, :, i].transpose(0, 2, 1, 3)) for s, i in zip((0, 1), idx)}
    scan = pdft.functional_scan(cmf, rdms, FUNCS, verbose=0)
    row = {'M': M, 't': t, 'thresh': float(d['thresh'][0]), 'ncfg': int(d['ncfg'][0]), 'E': E.tolist(), 'E2': E2.tolist(),
           'S2': d['s2'][idx].tolist(), 'J_var': jgap(*E), 'J_pt2': jgap(*(E + E2)), 'J_wfn_rdm': scan['wfn'][1] * HA2CM,
           'J_pdft': {x: scan[x][1] * HA2CM for x in FUNCS},
           'E_pdft': {x: [scan[x][0][s] for s in (0, 1)] for x in FUNCS}}
    rows.append(row)
    print('M = %3d t%02d %.0e ncfg %6d  J var %9.3f  +PT2 %9.3f (exact %.3f)  tPBE %9.3f (exact %.3f)  max |dJ| PDFT %.3f' % (
        M, t, row['thresh'], row['ncfg'], row['J_var'], row['J_pt2'], ex['J_casci'], row['J_pdft']['tPBE'],
        ex['J_pdft']['tPBE'], max(abs(row['J_pdft'][x] - ex['J_pdft'][x]) for x in FUNCS)), flush=True)
    json.dump({'exact': ex, 'rows': rows}, open(fout, 'w'), indent=1)
json.dump({'exact': ex, 'rows': rows}, open(fout, 'w'), indent=1)
print('wrote', fout)
