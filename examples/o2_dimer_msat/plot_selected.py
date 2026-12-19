"""Plot the (O2)2 M-saturation test with selected TPSCI (fixed thresh_foi):
    python plot_selected.py <sweepdir>/sel.json <out>/msat.json [out.png]
msat.json (full TPS space at each M, analyze.py) is drawn for comparison."""
import json, sys
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

d = json.load(open(sys.argv[1])); full = json.load(open(sys.argv[2]))['sweep']
out = sys.argv[3] if len(sys.argv) > 3 else 'o2_selected.png'
ex, rows = d['exact'], d['rows']
FUNCS = list(ex['J_pdft'])
foi = d.get('foi', '1e-6')
INK, INK2, GRID, LIGHT = '#191919', '#666666', '#e6e6e6', '#c8c8c8'
HL = {'tPBE': '#257de0', 'tPBE0': '#00b894', 'MC23': '#ee7fac'}
RAMP = ['#b6d5f8', '#6aabf1', '#2370cd', '#0e3d7e']
FLOOR = 1e-3
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                     'grid.color': GRID, 'grid.linewidth': 0.8, 'axes.axisbelow': True})
ts = sorted({r['t'] for r in rows}); thr = {r['t']: r['thresh'] for r in rows}
by = {t: sorted([r for r in rows if r['t'] == t], key=lambda r: r['M']) for t in ts}
last = by[ts[-1]]
M = np.array([r['M'] for r in last])
g = lambda rs, k: np.array([r[k] for r in rs])
gp = lambda rs, f: np.array([r['J_pdft'][f] for r in rs])
fM = np.array([r['M'] for r in full]); fJ = g(full, 'J_tpsci'); fP = {f: gp(full, f) for f in FUNCS}
err = lambda x, ref: np.maximum(abs(x - ref), FLOOR)
LT = [1e-3, 1e-2, 0.1, 1, 10, 100]; LL = ['≤0.001', '0.01', '0.1', '1', '10', '100']

fig, ax = plt.subplots(2, 2, figsize=(13, 9.5))
# (a) J against M at the tightest threshold
a = ax[0, 0]
for f in FUNCS:
    if f not in HL: a.plot(M, gp(last, f), '-', color=LIGHT, lw=1, zorder=1)
for f, c in HL.items():
    a.plot(M, gp(last, f), '-o', color=c, ms=4, lw=1.6, label=f'TPSCI-PDFT {f}', zorder=3)
    a.axhline(ex['J_pdft'][f], color=c, ls=':', lw=1.2, zorder=2)
a.plot(M, g(last, 'J_var'), '-s', color=INK, ms=4, lw=1.8, label='TPSCI (var)', zorder=3)
a.plot(M, g(last, 'J_pt2'), '--^', color=INK2, ms=4, lw=1.4, label='TPSCI+PT2', zorder=3)
a.axhline(ex['J_casci'], color=INK, ls=':', lw=1.2)
a.plot([], [], '-', color=LIGHT, label='TPSCI-PDFT, other 9 functionals')
a.plot([], [], ':', color=INK2, label='exact (CASCI, CASCI-PDFT)')
a.set_ylim(-46, 12); a.set_ylabel(r'$J$ (cm$^{-1}$)')
a.set_title('(a) J against M, selected TPSCI at %.0e' % thr[ts[-1]], loc='left', color=INK)
a.legend(frameon=False, fontsize=8.5, loc='upper right', ncol=2)

# (b) errors at the tightest threshold, all functionals
a = ax[0, 1]
for f in FUNCS:
    if f not in HL: a.plot(M, err(gp(last, f), ex['J_pdft'][f]), '-', color=LIGHT, lw=1)
for f, c in HL.items():
    a.plot(M, err(gp(last, f), ex['J_pdft'][f]), '-o', color=c, ms=4, lw=1.6)
a.plot(M, err(g(last, 'J_var'), ex['J_casci']), '-s', color=INK, ms=4, lw=1.8)
a.plot(M, err(g(last, 'J_pt2'), ex['J_casci']), '--^', color=INK2, ms=4, lw=1.4)
a.set_yscale('log'); a.set_ylim(5e-4, 100); a.set_yticks(LT, LL)
a.set_ylabel(r'$|J - J_\mathrm{exact}|$ (cm$^{-1}$)')
a.set_title('(b) Error of J at %.0e (all 12 functionals)' % thr[ts[-1]], loc='left', color=INK)

# (c) tPBE error per threshold, against the full TPS space at the same M
a = ax[1, 0]
for i, t in enumerate(ts):
    a.plot(g(by[t], 'M'), err(gp(by[t], 'tPBE'), ex['J_pdft']['tPBE']), '-o', color=RAMP[i % 4], ms=4, lw=1.6,
           label='selected, %.0e' % thr[t])
a.plot(fM, err(fP['tPBE'], ex['J_pdft']['tPBE']), '-', color=INK, lw=1.6, label='full TPS space at M')
a.plot(M, err(g(last, 'J_var'), ex['J_casci']), ':s', color=INK2, ms=3, lw=1.2, label='TPSCI (var) J, %.0e' % thr[ts[-1]])
a.set_yscale('log'); a.set_ylim(5e-4, 100); a.set_yticks(LT, LL)
a.set_ylabel(r'$|J - J_\mathrm{exact}|$, TPSCI-PDFT tPBE (cm$^{-1}$)')
a.set_xlabel('M (cluster states per electron-count sector)')
a.set_title('(c) tPBE: threshold vs M', loc='left', color=INK)
a.legend(frameon=False, fontsize=8.5, loc='lower left')

# (d) size of the variational space
a = ax[1, 1]
for i, t in enumerate(ts):
    a.plot(g(by[t], 'M'), g(by[t], 'ncfg'), '-o', color=RAMP[i % 4], ms=4, lw=1.6, label='selected, %.0e' % thr[t])
a.plot(fM, [sum(r['dim']) for r in full], '-', color=INK, lw=1.6, label='full TPS space (S = 0, 1, 2 sectors)')
a.set_yscale('log'); a.set_ylabel('configurations'); a.set_xlabel('M (cluster states per electron-count sector)')
a.set_title('(d) Size of the variational space', loc='left', color=INK)
a.legend(frameon=False, fontsize=8.5, loc='upper left')
for a in ax.flat: a.set_xticks([1, 4, 8, 12, 16, 20, 24, 28, 32, 36])
fig.suptitle(r'(O$_2$)$_2$, R = %.1f Å, %s, (%de, %do) in 2 clusters: selected TPSCI, thresh_foi = %s fixed, PT2 and PDFT at every threshold'
             '\nExact: J = %.2f cm$^{-1}$;  CASCI-PDFT J = %.1f to %.1f cm$^{-1}$ over 12 functionals' % (
                 ex['R'], ex['basis'], ex['nelecas'], ex['ncas'], foi, ex['J_casci'], min(ex['J_pdft'].values()),
                 max(ex['J_pdft'].values())), color=INK, fontsize=11, x=0.01, ha='left')
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(out, dpi=200); print('wrote', out)
