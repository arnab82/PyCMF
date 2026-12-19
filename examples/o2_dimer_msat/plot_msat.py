"""Plot the (O2)2 M-saturation test: python plot_msat.py <out>/msat.json [out.png]"""
import json, sys
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

d = json.load(open(sys.argv[1])); out = sys.argv[2] if len(sys.argv) > 2 else 'o2_msat.png'
ex, rows = d['exact'], d['sweep']
FUNCS = list(ex['J_pdft'])
H = 219474.6313705
M = np.array([r['M'] for r in rows])
Jt = np.array([r['J_tpsci'] for r in rows])
Jp = {f: np.array([r['J_pdft'][f] for r in rows]) for f in FUNCS}
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
HL = {'tPBE': '#257de0', 'tPBE0': '#00b894', 'MC23': '#ee7fac'}
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                     'grid.color': GRID, 'grid.linewidth': 0.8, 'axes.axisbelow': True})
fig, ax = plt.subplots(2, 2, figsize=(13, 9.5), sharex=True)
FLOOR = 1e-4

# (a) J against M with the exact values
a = ax[0, 0]
for f in FUNCS:
    if f not in HL: a.plot(M, Jp[f], '-', color='#c8c8c8', lw=1, zorder=1)
for f, c in HL.items():
    a.plot(M, Jp[f], '-o', color=c, ms=4, lw=1.6, label=f'TPS-CI-PDFT {f}', zorder=3)
    a.axhline(ex['J_pdft'][f], color=c, ls=':', lw=1.2, zorder=2)
a.plot(M, Jt, '-s', color=INK, ms=4, lw=1.8, label='TPS-CI', zorder=3)
a.axhline(ex['J_casci'], color=INK, ls=':', lw=1.2)
a.plot([], [], '-', color='#c8c8c8', label='TPS-CI-PDFT, other 9 functionals')
a.plot([], [], ':', color=INK2, label='exact (CASCI, CASCI-PDFT)')
a.set_ylim(-46, 12); a.set_ylabel(r'$J$ (cm$^{-1}$)')
a.set_title('(a) J against M', loc='left', color=INK)
a.legend(frameon=False, fontsize=8.5, loc='upper right', ncol=2)

# (b) error of J against M, log scale
a = ax[0, 1]
for f in FUNCS:
    if f not in HL: a.plot(M, np.maximum(abs(Jp[f] - ex['J_pdft'][f]), FLOOR), '-', color='#c8c8c8', lw=1)
for f, c in HL.items():
    a.plot(M, np.maximum(abs(Jp[f] - ex['J_pdft'][f]), FLOOR), '-o', color=c, ms=4, lw=1.6)
a.plot(M, np.maximum(abs(Jt - ex['J_casci']), FLOOR), '-s', color=INK, ms=4, lw=1.8)
a.set_yscale('log'); a.set_ylim(5e-5, 100)
a.set_yticks([1e-4, 1e-3, 1e-2, 0.1, 1, 10, 100], ['≤1e-4', '0.001', '0.01', '0.1', '1', '10', '100'])
a.set_ylabel(r'$|J - J_\mathrm{exact}|$ (cm$^{-1}$)')
a.set_title('(b) Error of J against the exact value (all 12 functionals)', loc='left', color=INK)

# (c) change of J per step in M: plateaus where it is ~0 but the error is not
a = ax[1, 0]
for f in FUNCS:
    if f not in HL: a.plot(M[1:], np.maximum(abs(np.diff(Jp[f])), FLOOR), '-', color='#c8c8c8', lw=1)
for f, c in HL.items():
    a.plot(M[1:], np.maximum(abs(np.diff(Jp[f])), FLOOR), '-o', color=c, ms=4, lw=1.6)
a.plot(M[1:], np.maximum(abs(np.diff(Jt)), FLOOR), '-s', color=INK, ms=4, lw=1.8)
a.set_yscale('log'); a.set_ylim(5e-5, 100)
a.set_yticks([1e-4, 1e-3, 1e-2, 0.1, 1, 10, 100], ['≤1e-4', '0.001', '0.01', '0.1', '1', '10', '100'])
a.set_ylabel(r'$|J(M) - J(M-1)|$ (cm$^{-1}$)'); a.set_xlabel('M (cluster states per electron-count sector)')
a.set_title('(c) Change of J per step in M', loc='left', color=INK)

# (d) state energy errors: wave function (quadratic) vs PDFT (linear in the wave-function error)
a = ax[1, 1]
SC = ['#191919', '#666666', '#a0a0a0']
for s in range(3):
    ew = np.array([r['E'][s] - ex['casci'][str(s)]['E'] for r in rows]) * H
    ep = np.array([r['E_pdft']['tPBE'][s] - ex['E_pdft']['tPBE'][str(s)] for r in rows]) * H
    a.plot(M, np.maximum(abs(ew), FLOOR), '-s', color=SC[s], ms=4, lw=1.6, label=f'TPS-CI, S = {s}')
    a.plot(M, np.maximum(abs(ep), FLOOR), '--o', color=HL['tPBE'], alpha=[1, 0.65, 0.35][s], ms=4, lw=1.6,
           label=f'TPS-CI-PDFT tPBE, S = {s}')
a.set_yscale('log'); a.set_ylim(5e-5, 2e3)
a.set_yticks([1e-4, 1e-3, 1e-2, 0.1, 1, 10, 100, 1000], ['≤1e-4', '0.001', '0.01', '0.1', '1', '10', '100', '1000'])
a.set_ylabel(r'$|E - E_\mathrm{exact}|$ (cm$^{-1}$)'); a.set_xlabel('M (cluster states per electron-count sector)')
a.set_title('(d) State energy errors: TPS-CI vs TPS-CI-PDFT', loc='left', color=INK)
a.legend(frameon=False, fontsize=8.5, ncol=2, loc='upper right')
for a in ax.flat: a.set_xticks([1, 4, 8, 12, 16, 20, 24, 28, 32, 36]); a.tick_params(labelbottom=True)
fig.suptitle(r'(O$_2$)$_2$ H-geometry, R = %.1f Å, %s, (%de, %do) in 2 clusters (one per O$_2$): full TPS-CI with M cluster states per sector'
             '\nExact (CASCI in the same orbitals): J = %.2f cm$^{-1}$;  CASCI-PDFT J = %.1f to %.1f cm$^{-1}$ over 12 functionals' % (
                 ex['R'], ex['basis'], ex['nelecas'], ex['ncas'], ex['J_casci'], min(ex['J_pdft'].values()),
                 max(ex['J_pdft'].values())), color=INK, fontsize=11, x=0.01, ha='left')
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(out, dpi=200); print('wrote', out)
