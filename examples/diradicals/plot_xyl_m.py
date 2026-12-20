"""m-xylylene (12e,12o), 3 clusters: TPSCI, TPSCI+PT2 and TPSCI-PDFT J against M at several thresh_cipsi,
with the exact CASCI and CASCI-PDFT values as reference lines.
    python plot_xyl_m.py out.png sel.json [sel.json ...]
Rows from all sel.json files (from xyl_analyze.py) are merged; only thresholds present at >= 2 M values are drawn."""
import json, sys
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

out, files = sys.argv[1], sys.argv[2:]
rows, ex = [], None
for f in files:
    d = json.load(open(f)); ex = ex or d['exact']; rows += d['rows']
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
RAMP = ['#86bcf4', '#4f97e8', '#2370cd', '#0b2f5c']
FC = {'tPBE': '#257de0', 'tPBE0': '#00b894', 'MC23': '#ee7fac', 'ftPBE': '#f47230'}
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                     'grid.color': GRID, 'grid.linewidth': 0.8, 'axes.axisbelow': True})
key = lambda x: float('%.0e' % x)
ts = sorted({key(r['thresh']) for r in rows}, reverse=True)
ts = [t for t in ts if len({r['M'] for r in rows if key(r['thresh']) == t}) >= 2]
by = {t: sorted([r for r in rows if key(r['thresh']) == t], key=lambda r: r['M']) for t in ts}
col = {t: RAMP[round(i * (len(RAMP) - 1) / max(len(ts) - 1, 1))] for i, t in enumerate(ts)}
Ms = sorted({r['M'] for r in rows})

fig, ax = plt.subplots(1, 3, figsize=(16, 6.4))
for a, (title, get, ref) in zip(ax[:2], [('(a) TPSCI (variational)', lambda r: r['J_var'], ex['J_casci']),
                                         ('(b) TPSCI+PT2', lambda r: r['J_pt2'], ex['J_casci'])]):
    for t in ts:
        a.plot([r['M'] for r in by[t]], [get(r) for r in by[t]], '-o', color=col[t], ms=4, lw=1.6,
               label='thresh_cipsi = %.0e' % t)
    a.axhline(ref, color=INK, ls='--', lw=1.3, label='exact CASCI %.0f' % ref)
    a.set_title(title, loc='left', color=INK)
a = ax[2]; nM = {t: len(by[t]) for t in ts}; tt = [t for t in ts if nM[t] == max(nM.values())][-1]
for f, c in FC.items():
    a.plot([r['M'] for r in by[tt]], [r['J_pdft'][f] for r in by[tt]], '-o', color=c, ms=4, lw=1.6, label=f)
    a.axhline(ex['J_pdft'][f], color=c, ls='--', lw=1.1)
a.plot([], [], '--', color=INK2, label='exact CASCI-PDFT (dashed)')
a.set_title('(c) TPSCI-PDFT, thresh_cipsi = %.0e' % tt, loc='left', color=INK)
for a in ax:
    a.set_xlabel('M (cluster states per electron-count sector)'); a.set_xticks(Ms)
    a.set_ylabel(r'J (cm$^{-1}$)'); a.legend(frameon=False, fontsize=8.5, loc='upper center', bbox_to_anchor=(0.5, -0.14), ncol=2)
ax[1].set_ylim(ax[0].get_ylim())
fig.suptitle('m-xylylene, triplet geometry, %s%s, (%de, %do) in 3 clusters (CH$_2$–C σ,σ*,p | ring π | CH$_2$–C σ,σ*,p): '
             'J = ΔE$_{ST}$/2 against M\nExact: CASCI J = %.0f cm$^{-1}$ (%.2f kcal/mol vertical gap); CASCI-PDFT tPBE %.0f cm$^{-1}$'
             % (ex['basis'], ', ooCMF orbitals' if ex.get('oocmf') else ', SA-CASSCF orbitals', ex['nelecas'], ex['ncas'], ex['J_casci'], ex['gap_casci_kcal'], ex['J_pdft']['tPBE']),
             color=INK, fontsize=11, x=0.01, ha='left')
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig(out, dpi=200); print('wrote', out)
