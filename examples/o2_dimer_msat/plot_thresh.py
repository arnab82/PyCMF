"""(O2)2 threshold scan at fixed M: how TPSCI (var), TPSCI+PT2 and TPSCI-PDFT J converge as thresh_cipsi is tightened,
and the extrapolation of J against dJ_PT2 = J(var+PT2) - J(var) from the loose thresholds (window FIT, as Cr2).
    python plot_thresh.py <scan foi A>/sel.json [<scan foi B>/sel.json] [out.png]"""
import json, sys
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

files = [a for a in sys.argv[1:] if a.endswith('.json')]
out = ([a for a in sys.argv[1:] if a.endswith('.png')] or ['o2_thresh.png'])[0]
runs = [json.load(open(f)) for f in files]
labels = [f.split('/')[-2].replace('thr_', '').replace('foi', 'thresh_foi = ') for f in files]
ex = runs[0]['exact']; FUNCS = list(ex['J_pdft']); H = 219474.6313705
FIT = 4                                                    # loosest FIT thresholds (1e-3 .. 2e-4) for the extrapolation
INK, INK2, GRID, LIGHT = '#191919', '#666666', '#e6e6e6', '#c8c8c8'
HL = {'tPBE': '#257de0', 'tPBE0': '#00b894', 'MC23': '#ee7fac'}
FLOOR = 1e-4
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                     'grid.color': GRID, 'grid.linewidth': 0.8, 'axes.axisbelow': True})
R = sorted(runs[0]['rows'], key=lambda r: r['t'])
th = np.array([r['thresh'] for r in R]); nc = [r['ncfg'] for r in R]
Jv = np.array([r['J_var'] for r in R]); Jp2 = np.array([r['J_pt2'] for r in R])
Jp = {f: np.array([r['J_pdft'][f] for r in R]) for f in FUNCS}
err = lambda x, ref: np.maximum(abs(x - ref), FLOOR)
LT = [1e-4, 1e-3, 1e-2, 0.1, 1, 10]; LL = ['≤1e-4', '0.001', '0.01', '0.1', '1', '10']

fig, ax = plt.subplots(2, 2, figsize=(13, 9.5))
# (a) error of J against the threshold
a = ax[0, 0]
for f in FUNCS:
    if f not in HL: a.plot(th, err(Jp[f], ex['J_pdft'][f]), '-', color=LIGHT, lw=1)
for f, c in HL.items():
    a.plot(th, err(Jp[f], ex['J_pdft'][f]), '-o', color=c, ms=4, lw=1.6, label=f'TPSCI-PDFT {f}')
a.plot(th, err(Jv, ex['J_casci']), '-s', color=INK, ms=4, lw=1.8, label='TPSCI (var)')
a.plot(th, err(Jp2, ex['J_casci']), '--^', color=INK2, ms=4, lw=1.4, label='TPSCI+PT2')
for run, lab in zip(runs[1:], labels[1:]):
    rr = sorted(run['rows'], key=lambda r: r['t'])
    t2 = [r['thresh'] for r in rr]
    a.plot(t2, err(np.array([r['J_pdft']['tPBE'] for r in rr]), ex['J_pdft']['tPBE']), 'o', mfc='none', color=HL['tPBE'],
           ms=7, label=f'tPBE, {lab}')
    a.plot(t2, err(np.array([r['J_var'] for r in rr]), ex['J_casci']), 's', mfc='none', color=INK, ms=7,
           label=f'TPSCI (var), {lab}')
a.plot([], [], '-', color=LIGHT, label='TPSCI-PDFT, other 9 functionals')
a.set_xscale('log'); a.invert_xaxis(); a.set_yscale('log'); a.set_ylim(5e-5, 30); a.set_yticks(LT, LL)
a.set_xlabel('thresh_cipsi (tighter →)'); a.set_ylabel(r'$|J - J_\mathrm{exact}|$ (cm$^{-1}$)')
a.set_title('(a) Error of J as thresh_cipsi is tightened (%s)' % labels[0], loc='left', color=INK)
a.legend(frameon=False, fontsize=8, loc='upper right', bbox_to_anchor=(1, 0.9))
for x, n in list(zip(th, nc))[::2]:
    a.annotate(str(n), (x, 15), ha='center', fontsize=7.5, color=INK2)
a.annotate('configurations:', (th[0], 15), xytext=(-30, 0), textcoords='offset points', ha='right', fontsize=7.5, color=INK2)

# (b) J against dJ_PT2 with linear extrapolation from the loose thresholds
a = ax[0, 1]
x = Jp2 - Jv
xx = np.array([x[:FIT].min() * 1.15, 0])
for k, y, c, ref in [('TPSCI (var)', Jv, INK, ex['J_casci'])] + [(f'TPSCI-PDFT {f}', Jp[f], HL[f], ex['J_pdft'][f]) for f in HL]:
    a.plot(x[:FIT], y[:FIT], 'o' if 'PDFT' in k else 's', color=c, ms=6, label=k)
    a.plot(x[FIT:], y[FIT:], 'o' if 'PDFT' in k else 's', mfc='none', color=c, ms=6)
    b = np.polyfit(x[:FIT], y[:FIT], 1)
    a.plot(xx, np.polyval(b, xx), '--', color=c, lw=1.2)
    a.plot(0, ref, '*', color=c, ms=13, mec='white', zorder=5)
    a.annotate('%.2f (exact %.2f)' % (b[1], ref), (0, b[1]), xytext=(6, 4 if 'var' in k else -12),
               textcoords='offset points', fontsize=8, color=c)
a.plot([], [], 'o', mfc='none', color=INK2, label='tighter thresholds (not fitted)')
a.plot([], [], '*', color=INK2, ms=11, label='exact')
a.set_xlim(x.min() * 1.1, -x.min() * 0.45)
a.set_xlabel(r'$\Delta J_\mathrm{PT2} = J(\mathrm{var+PT2}) - J(\mathrm{var})$ (cm$^{-1}$)'); a.set_ylabel(r'$J$ (cm$^{-1}$)')
a.set_title('(b) J vs ΔJ_PT2, linear fit over %.0e–%.0e' % (th[0], th[FIT - 1]), loc='left', color=INK)
a.legend(frameon=False, fontsize=8, loc='lower left', ncol=2)

# (c) the PDFT correction to J, J(PDFT) - J(var)
a = ax[1, 0]
for f in FUNCS:
    if f not in HL: a.plot(th, Jp[f] - Jv, '-', color=LIGHT, lw=1)
for f, c in HL.items():
    a.plot(th, Jp[f] - Jv, '-o', color=c, ms=4, lw=1.6, label=f)
    a.axhline(ex['J_pdft'][f] - ex['J_casci'], color=c, ls=':', lw=1.2)
a.set_xscale('log'); a.invert_xaxis()
a.set_xlabel('thresh_cipsi (tighter →)'); a.set_ylabel(r'$J(\mathrm{PDFT}) - J(\mathrm{var})$ (cm$^{-1}$)')
a.set_title('(c) PDFT shift of J, J(TPSCI-PDFT) − J(TPSCI); dotted: exact', loc='left', color=INK)
a.legend(frameon=False, fontsize=8.5, loc='upper right')

# (d) state energy errors: variational (quadratic in the wave-function error) vs PDFT (linear)
a = ax[1, 1]
SC = ['#191919', '#666666', '#a0a0a0']
for s in range(3):
    ew = np.array([r['E'][s] - ex['casci'][str(s)]['E'] for r in R]) * H
    e2 = np.array([r['E'][s] + r['E2'][s] - ex['casci'][str(s)]['E'] for r in R]) * H
    ep = np.array([r['E_pdft']['tPBE'][s] - ex['E_pdft']['tPBE'][str(s)] for r in R]) * H
    a.plot(th, np.maximum(abs(ew), FLOOR), '-s', color=SC[s], ms=4, lw=1.6, label=f'TPSCI (var), S = {s}')
    a.plot(th, np.maximum(abs(ep), FLOOR), '--o', color=HL['tPBE'], alpha=[1, 0.65, 0.35][s], ms=4, lw=1.6,
           label=f'TPSCI-PDFT tPBE, S = {s}')
a.set_xscale('log'); a.invert_xaxis(); a.set_yscale('log'); a.set_ylim(5e-5, 300)
a.set_yticks(LT + [100], LL + ['100'])
a.set_xlabel('thresh_cipsi (tighter →)'); a.set_ylabel(r'$|E - E_\mathrm{exact}|$ (cm$^{-1}$)')
a.set_title('(d) State energy errors', loc='left', color=INK)
a.legend(frameon=False, fontsize=8, ncol=1, loc='upper right')
fig.suptitle(r'(O$_2$)$_2$, R = %.1f Å, %s, (%de, %do) in 2 clusters, M = %d: selected TPSCI as thresh_cipsi is tightened, PT2 and PDFT at each'
             '\nExact: J = %.2f cm$^{-1}$;  CASCI-PDFT J = %.1f to %.1f cm$^{-1}$ over 12 functionals' % (
                 ex['R'], ex['basis'], ex['nelecas'], ex['ncas'], R[0]['M'], ex['J_casci'], min(ex['J_pdft'].values()),
                 max(ex['J_pdft'].values())), color=INK, fontsize=11, x=0.01, ha='left')
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(out, dpi=200); print('wrote', out)
