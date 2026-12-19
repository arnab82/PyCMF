"""(O2)2: M convergence of TPSCI (var), TPSCI+PT2 and TPSCI-PDFT J at several thresh_cipsi, against the exact values.
    python plot_m_thresh.py <sweepdir>/sel.json <out>/msat.json [out.png]
msat.json (full TPS space at each M) is the no-threshold limit."""
import json, sys
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

d = json.load(open(sys.argv[1])); full = json.load(open(sys.argv[2]))['sweep']
out = sys.argv[3] if len(sys.argv) > 3 else 'o2_m_thresh.png'
ex, rows = d['exact'], d['rows']
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
RAMP = ['#b6d5f8', '#86bcf4', '#4f97e8', '#2370cd', '#14529f', '#0b2f5c']
FLOOR = 1e-4
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                     'grid.color': GRID, 'grid.linewidth': 0.8, 'axes.axisbelow': True})
ts = sorted({r['t'] for r in rows}); thr = {r['t']: r['thresh'] for r in rows}
by = {t: sorted([r for r in rows if r['t'] == t], key=lambda r: r['M']) for t in ts}
col = {t: RAMP[round(i * (len(RAMP) - 1) / max(len(ts) - 1, 1))] for i, t in enumerate(ts)}
fM = np.array([r['M'] for r in full])
err = lambda x, ref: np.maximum(abs(np.asarray(x) - ref), FLOOR)
LT = [1e-4, 1e-3, 1e-2, 0.1, 1, 10, 100]; LL = ['≤1e-4', '0.001', '0.01', '0.1', '1', '10', '100']

panels = [('(a) TPSCI (variational)', lambda r: r['J_var'], lambda r: r['J_tpsci'], ex['J_casci']),
          ('(b) TPSCI+PT2', lambda r: r['J_pt2'], None, ex['J_casci']),
          ('(c) TPSCI-PDFT tPBE', lambda r: r['J_pdft']['tPBE'], lambda r: r['J_pdft']['tPBE'], ex['J_pdft']['tPBE']),
          ('(d) TPSCI-PDFT MC23', lambda r: r['J_pdft']['MC23'], lambda r: r['J_pdft']['MC23'], ex['J_pdft']['MC23'])]
fig, ax = plt.subplots(2, 2, figsize=(13, 9.5), sharex=True, sharey=True)
for a, (title, get, getf, ref) in zip(ax.flat, panels):
    for t in ts:
        a.plot([r['M'] for r in by[t]], err([get(r) for r in by[t]], ref), '-o', color=col[t], ms=3.5, lw=1.6,
               label='thresh_cipsi = %.0e' % thr[t])
    if getf is not None:
        a.plot(fM, err([getf(r) for r in full], ref), '--', color=INK, lw=1.4, label='full TPS space (no threshold)')
    a.set_yscale('log'); a.set_ylim(5e-5, 100); a.set_yticks(LT, LL)
    a.set_title('%s: |J − J_exact|, exact %.2f cm$^{-1}$' % (title, ref), loc='left', color=INK)
    a.set_xticks([1, 4, 8, 12, 16, 20, 24, 28, 32, 36]); a.tick_params(labelbottom=True, labelleft=True)
for a in ax[1]: a.set_xlabel('M (cluster states per electron-count sector)')
for a in ax[:, 0]: a.set_ylabel(r'$|J - J_\mathrm{exact}|$ (cm$^{-1}$)')
h, l = ax[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', ncol=len(l), frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.0))
fig.suptitle(r'(O$_2$)$_2$, R = %.1f Å, %s, (%de, %do) in 2 clusters: M convergence of J at several thresh_cipsi '
             '(thresh_foi = %s fixed, PT2 and PDFT at each)\nExact: CASCI J = %.2f cm$^{-1}$; CASCI-PDFT tPBE %.2f, MC23 %.2f cm$^{-1}$' % (
                 ex['R'], ex['basis'], ex['nelecas'], ex['ncas'], d.get('foi', '1e-8'), ex['J_casci'],
                 ex['J_pdft']['tPBE'], ex['J_pdft']['MC23']), color=INK, fontsize=11, x=0.01, ha='left')
fig.tight_layout(rect=(0, 0.04, 1, 0.95))
fig.savefig(out, dpi=200); print('wrote', out)
