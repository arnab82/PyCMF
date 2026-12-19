"""(O2)2: J against R from SA-CASSCF, SC-NEVPT2 and MC-PDFT (12 functionals), cc-pVDZ and aug-cc-pVTZ.
    python plot_nevpt2_ref.py nevpt2_ref.json [out.png]"""
import json, sys
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

rows = json.load(open(sys.argv[1])); out = sys.argv[2] if len(sys.argv) > 2 else 'o2_nevpt2_ref.png'
FUNCS = list(rows[0]['J_pdft'])
INK, INK2, GRID, LIGHT = '#191919', '#666666', '#e6e6e6', '#c8c8c8'
HL = {'tPBE': '#257de0', 'tPBE0': '#00b894', 'MC23': '#ee7fac', 'ftPBE': '#f47230'}
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                     'grid.color': GRID, 'grid.linewidth': 0.8, 'axes.axisbelow': True})
bases = sorted({r['basis'] for r in rows}, key=lambda b: ('aug' in b, b))
fig, ax = plt.subplots(1, 3, figsize=(16, 5.6))
for k, b in enumerate(bases):
    rs = sorted([r for r in rows if r['basis'] == b], key=lambda r: r['R'])
    R = [r['R'] for r in rs]
    a = ax[k]
    for f in FUNCS:
        if f not in HL: a.plot(R, [-r['J_pdft'][f] for r in rs], '-', color=LIGHT, lw=1)
    for f, c in HL.items():
        a.plot(R, [-r['J_pdft'][f] for r in rs], '-o', color=c, ms=4, lw=1.6, label=f'MC-PDFT {f}')
    a.plot(R, [-r['J_casci'] for r in rs], ':s', color=INK2, ms=4, lw=1.4, label='SA-CASSCF(12e,8o)')
    a.plot(R, [-r['J_nevpt2'] for r in rs], '-D', color=INK, ms=5, lw=2.2, label='SC-NEVPT2 (reference)')
    a.plot([], [], '-', color=LIGHT, label='MC-PDFT, other 8 functionals')
    a.set_yscale('log'); a.set_xlabel('R (Å)'); a.set_ylabel(r'$-J$ (cm$^{-1}$, antiferromagnetic)')
    a.set_title('(%s) J against R, %s' % ('ab'[k], b), loc='left', color=INK)
    if k == 0: a.legend(frameon=False, fontsize=8.5, loc='upper right')
# (c) each functional relative to NEVPT2, largest basis, every R
a = ax[2]
b = bases[-1]
rs = sorted([r for r in rows if r['basis'] == b], key=lambda r: r['R'])
x = np.arange(len(FUNCS) + 1)
names = ['SA-CASSCF'] + FUNCS
for i, r in enumerate(rs):
    rel = [r['J_casci'] / r['J_nevpt2']] + [r['J_pdft'][f] / r['J_nevpt2'] for f in FUNCS]
    a.plot(x, rel, 'o', color=['#b6d5f8', '#6aabf1', '#2370cd', '#14529f', '#0b2f5c'][i % 5], ms=6, label='R = %.1f Å' % r['R'])
a.axhline(1, color=INK, lw=1.2)
a.set_xticks(x, names, rotation=60, ha='right', fontsize=8.5)
a.set_ylabel(r'$J / J_\mathrm{NEVPT2}$'); a.grid(axis='x', visible=False)
a.set_title('(c) J relative to NEVPT2, %s' % b, loc='left', color=INK)
a.legend(frameon=False, fontsize=8.5, loc='upper left', ncol=2)
fig.suptitle(r'(O$_2$)$_2$ H geometry: SC-NEVPT2 reference for J (H = $-2J\,\mathbf{S}_A\cdot\mathbf{S}_B$), on SA-CASSCF(12e,8o) over S = 0, 1, 2; '
             'MC-PDFT on the same states', color=INK, fontsize=11, x=0.01, ha='left')
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(out, dpi=200); print('wrote', out)
