"""m-xylylene adiabatic singlet-triplet gap from the (12e,12o) 3-cluster TPSCI / TPSCI-PDFT runs at the two geometries,
    dE_ST = E_S(singlet geometry) - E_T(triplet geometry)   (kcal/mol, no ZPE),
against the exact CASCI(12,12) / CASCI-PDFT values in the same (ooCMF) orbitals and experiment (9.6 +- 0.2 kcal/mol).
    python xyl_adiabatic.py <cl_T dir> <cl_S dir> [out.png] [thresh]
Each dir holds exact.json and mscan/sel.json (xyl_cluster.py, selected_sweep.jl, xyl_analyze.py)."""
import json, os, sys
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HA2KCAL = 627.5094740631
dT, dS = sys.argv[1], sys.argv[2]
out = sys.argv[3] if len(sys.argv) > 3 else 'xyl_adiabatic.png'
THR = float(sys.argv[4]) if len(sys.argv) > 4 else 1e-4
# experiment and molecule from the geometry path (diradical_gap.EXP), m-xylylene by default
EXPS = {'mxyl': ('m-xylylene', 9.6, 0.2), 'obz': ('o-benzyne', -37.5, 0.3), 'mbz': ('m-benzyne', -21.0, 0.3),
        'pbz': ('p-benzyne', -3.8, 0.5), 'p23': ('2,3-didehydropyridine', None, None),
        'p26': ('2,6-didehydropyridine', None, None), 'p25': ('2,5-didehydropyridine', None, None),
        'tmm': ('trimethylenemethane', 16.1, 0.1), 'tme': ('tetramethyleneethane (planar)', None, None)}
FUNCS = ['tLDA', 'ftLDA', 'tPBE', 'ftPBE', 'tBLYP', 'ftBLYP', 'trevPBE', 'ftrevPBE', 'tOPBE', 'tM06L', 'tPBE0', 'MC23']
load = lambda d, f: json.load(open(os.path.join(d, f)))
eT, eS = load(dT, 'exact.json'), load(dS, 'exact.json')
NAME, EXP, EXP_ERR = EXPS[os.path.dirname(eT['geom']).split('/')[-1] if os.path.dirname(eT['geom']).split('/')[-1] in EXPS else 'mxyl']
rows = lambda d: {r['M']: r for r in load(d, 'mscan/sel.json')['rows'] if abs(r['thresh'] - THR) < 1e-3 * THR}
rT, rS = rows(dT), rows(dS)
Ms = sorted(set(rT) & set(rS))

# exact (same orbitals): CASCI and CASCI-PDFT; rows store [S = 0, S = 1]
ex = {'CASCI': (eS['casci']['0']['E'] - eT['casci']['1']['E']) * HA2KCAL}
ex.update({f: (eS['E_pdft'][f]['0'] - eT['E_pdft'][f]['1']) * HA2KCAL for f in FUNCS})
gap = {'TPSCI': [], 'TPSCI+PT2': []}; gap.update({f: [] for f in FUNCS})
for M in Ms:
    s, t = rS[M], rT[M]
    gap['TPSCI'].append((s['E'][0] - t['E'][1]) * HA2KCAL)
    gap['TPSCI+PT2'].append((s['E'][0] + s['E2'][0] - t['E'][1] - t['E2'][1]) * HA2KCAL)
    for f in FUNCS:
        gap[f].append((dict(s['E_pdft'])[f][0] - dict(t['E_pdft'])[f][1]) * HA2KCAL)

print('adiabatic dE_ST (kcal/mol), thresh_cipsi %.0e; exp %s' % (THR, '%.1f +- %.1f' % (EXP, EXP_ERR) if EXP is not None else 'none'))
print('%-10s' % 'M' + ''.join('%8d' % M for M in Ms) + '   exact')
print('%-10s' % 'TPSCI' + ''.join('%8.2f' % g for g in gap['TPSCI']) + '%8.2f' % ex['CASCI'])
print('%-10s' % '+PT2' + ''.join('%8.2f' % g for g in gap['TPSCI+PT2']) + '%8.2f' % ex['CASCI'])
for f in FUNCS:
    print('%-10s' % f + ''.join('%8.2f' % g for g in gap[f]) + '%8.2f' % ex[f])
json.dump({'thresh': THR, 'M': Ms, 'gap': gap, 'exact': ex, 'exp': [EXP, EXP_ERR]},
          open(os.path.splitext(out)[0] + '.json', 'w'), indent=1)

INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
SER = [('TPSCI', '#191919', '-'), ('tPBE', '#257de0', '-'), ('ftPBE', '#f47230', '-'), ('tPBE0', '#00b894', '-'),
       ('MC23', '#ee7fac', '-')]
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                     'grid.color': GRID, 'grid.linewidth': 0.8, 'axes.axisbelow': True})
fig, ax = plt.subplots(figsize=(8.5, 5.6))
if EXP is not None:
    ax.axhspan(EXP - EXP_ERR, EXP + EXP_ERR, color='#c8c8c8', alpha=0.6, lw=0)
    ax.text(Ms[0], EXP - EXP_ERR if EXP < 0 else EXP + EXP_ERR, ' experiment %.1f ± %.1f' % (EXP, EXP_ERR), ha='left',
            va='top' if EXP < 0 else 'bottom', color=INK2, fontsize=9)
for name, c, ls in SER:
    ref = ex['CASCI' if name == 'TPSCI' else name]
    ax.plot(Ms, gap[name], ls, marker='o', color=c, ms=4, lw=1.7, label='%s (exact %.2f)' % (name, ref))
    ax.axhline(ref, color=c, ls='--', lw=1.0)
if Ms[-1] / Ms[0] > 20:
    ax.set_xscale('log')
ax.set_xticks(Ms, [str(m) for m in Ms]); ax.minorticks_off(); ax.set_xlabel('M (cluster states per electron-count sector)')
ax.set_ylabel(r'adiabatic $\Delta E_{ST}$ (kcal/mol)')
ax.legend(frameon=False, fontsize=8.5, loc='upper center', bbox_to_anchor=(0.5, -0.13), ncol=3)
ax.set_title(NAME + ' adiabatic singlet–triplet gap, %s, %s orbitals, %s\n'
             'TPSCI / TPSCI-PDFT (thresh_cipsi %.0e) against M; dashed: exact CASCI / CASCI-PDFT in the same orbitals'
             % ({'pi(8e,8o)': 'π (8e,8o) in 3 clusters', 'sigma2+pi6(8e,8o)': 'σ (2e,2o) | π (6e,6o)'}.get(eT.get('space'), '(12e,12o) in 3 clusters'),
                'SA-ooCMF' if eT.get('sa_oocmf') else 'ooCMF' if eT.get('oocmf') else 'SA-CASSCF', eT['basis'], THR), loc='left', color=INK, fontsize=10)
fig.tight_layout()
fig.savefig(out, dpi=200); print('wrote', out)
