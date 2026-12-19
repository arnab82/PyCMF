"""Cr2 (32e,38o) def2-SVP: saturation of J with M (TPSCI, TPSCI+PT2, TPSCI-PDFT) at fixed selection thresholds.

  python plot_m_saturation.py status.txt [out.png]       # status.txt = output of bigred/status.sh

(a): J against M at thresh 4e-4. (b): |J(M) - J(previous M)| for each step in M, every method.
J / cm-1 for H = -2J SA.SB.
"""
import os
import re, sys
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

def read_status(path, root=os.environ.get('STATUS_ROOT', 'scan_f100')):   # STATUS_ROOT=scan_foi1e-6 for the fixed-foi scan
    data, M, inside = {}, None, False                     # data[thresh][M][method] = J
    for line in open(path):
        s = line.strip()
        if s.startswith('################'):
            inside = s.rstrip('/').endswith(root); continue
        if not inside: continue
        m = re.match(r'== M(\d+)$', s)
        if m: M = int(m.group(1)); tags = {}; continue
        if s.startswith('== '): M = None; continue
        if M is None: continue
        m = re.match(r'(t\d\d) eps (\S+) ncfg\s+(\d+)\s+J\(var\)\s+(\S+)\s+J\(\+PT2\)\s+(\S+)', s)
        if m:
            tags[m.group(1)] = th = float(m.group(2))
            data.setdefault(th, {}).setdefault(M, {}).update(var=float(m.group(4)), PT2=float(m.group(5)))
            continue
        m = re.match(r'(t\d\d) PDFT J: (.*?)\s*(\(range.*)?$', s)
        if m and m.group(1) in tags:
            w = m.group(2).split()
            data[tags[m.group(1)]][M].update({w[i]: float(w[i + 1]) for i in range(0, len(w), 2)})
    return data

data = read_status(sys.argv[1] if len(sys.argv) > 1 else 'status.txt')
out = sys.argv[2] if len(sys.argv) > 2 else 'cr2_M_saturation.png'
INK, INK2, GRID, BAND = '#191919', '#666666', '#e6e6e6', '#e3e3e3'
SHOW = ['var', 'PT2', 'tPBE', 'tPBE0', 'MC23']
STY = {'var': dict(color='#8a8a8a', ls='--', marker='s', mfc='white'), 'PT2': dict(color=INK, ls='-', marker='s'),
       'tPBE': dict(color='#257de0', ls='-', marker='o'), 'tPBE0': dict(color='#00b894', ls='-', marker='o'),
       'MC23': dict(color='#ee7fac', ls='-', marker='o')}
LAB = {'var': 'TPSCI (variational)', 'PT2': 'TPSCI + PT2', 'tPBE': 'TPSCI-PDFT tPBE', 'tPBE0': 'TPSCI-PDFT tPBE0',
       'MC23': 'TPSCI-PDFT MC23'}
FUN = lambda d: [k for k in d if k not in ('var', 'PT2')]
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                     'grid.color': GRID, 'grid.linewidth': 0.8, 'axes.axisbelow': True})
def mk(ax, m, x, y, **kw):
    s = STY[m]
    ax.plot(x, y, ls=s['ls'], marker=s['marker'], color=s['color'], mfc=s.get('mfc', s['color']),
            mec=s['color'] if 'mfc' in s else 'white', ms=7, mew=1.4, lw=1.8, **kw)

fig = plt.figure(figsize=(12, 10))
TH = float(os.environ.get('PLOT_THRESH', '4e-4'))   # PLOT_THRESH=1e-4 for the tightest fixed-foi threshold
ROOT = os.environ.get('STATUS_ROOT', 'scan_f100')
FOI = ('thresh_foi = ' + ROOT[8:] + ' fixed') if ROOT.startswith('scan_foi') else 'thresh_foi = thresh/' + ROOT[6:]
gs = GridSpec(2, 1, figure=fig, height_ratios=[1, 1], hspace=0.38)
allM = sorted(data[TH])
for k, th in enumerate([TH]):
    ax = fig.add_subplot(gs[0, 0]); d = data[th]; Ms = sorted(d)
    pm = [M for M in Ms if len(FUN(d[M]))]
    ax.fill_between(pm, [min(d[M][f] for f in FUN(d[M])) for M in pm], [max(d[M][f] for f in FUN(d[M])) for M in pm],
                    color=BAND, lw=0, label='TPSCI-PDFT, range of 12 functionals')
    for m in SHOW:
        xs = [M for M in Ms if m in d[M]]
        mk(ax, m, xs, [d[M][m] for M in xs], label=LAB[m])
        ax.annotate(f'{d[xs[-1]][m]:.2f}', (xs[-1], d[xs[-1]][m]), xytext=(7, 0), textcoords='offset points',
                    va='center', fontsize=9, color=INK)
    ax.set_xticks(allM); ax.set_xlim(5, max(allM) + 8); ax.set_ylim(-40.5, -19)
    ax.set_xlabel('M (cluster states per Fock sector)')
    ax.set_title(f'(a) J against M, thresh = {th:.0e}', loc='left', color=INK)
    if k: ax.tick_params(labelleft=False)
    else: ax.set_ylabel(r'$J$ (cm$^{-1}$)')
    miss = [M for M in allM if M not in pm]
    if miss: ax.annotate('PDFT pending: M = ' + ', '.join(map(str, miss)), xy=(0.98, 0.5), xycoords='axes fraction',
                         ha='right', fontsize=9, color=INK2)
h, l = fig.axes[0].get_legend_handles_labels()
# (b) change of J per step in M for every method: x = method, colour = step in M
ax = fig.add_subplot(gs[1, :])
d6 = data[TH]
meths = ['var', 'PT2'] + FUN(d6[min(d6)])
NAME = {'var': 'TPSCI\nvar', 'PT2': 'TPSCI\n+PT2'}
steps = list(zip(allM[:-1], allM[1:]))
RAMP = ['#b6d5f8', '#6aabf1', '#2370cd', '#0e3d7e']          # ordinal blue, light = small M
SCOL = [RAMP[i] for i in np.linspace(0, len(RAMP) - 1, len(steps)).round().astype(int)]
dx = dict(zip(steps, np.linspace(-0.27, 0.27, len(steps))))
for th, filled in ((TH, True),):
    d = data[th]
    for c, mkr, (lo, hi) in zip(SCOL, 'osv^D', steps):
        xs, ys = [], []
        for i, m in enumerate(meths):
            if lo in d and hi in d and m in d[lo] and m in d[hi]:
                xs.append(i + dx[(lo, hi)] + (0 if filled else 0.07)); ys.append(max(abs(d[hi][m] - d[lo][m]), 0.005))
        ax.plot(xs, ys, ls='none', marker=mkr, ms=8, color=c,
                mfc=c if filled else 'white', mec='white' if filled else c, mew=1.3,
                label=f'M {lo} → {hi}' if filled else None)
ax.axvspan(1.5, len(meths) - 0.5, color='#f5f5f5', zorder=0, lw=0)
ax.text(len(meths) - 0.55, 14, 'TPSCI-PDFT functionals', ha='right', va='center', fontsize=9, color=INK2)
ax.set_yscale('log'); ax.set_ylim(0.005, 20)
ax.set_yticks([0.01, 0.03, 0.1, 0.3, 1, 3, 10], ['0.01', '0.03', '0.1', '0.3', '1', '3', '10'])
ax.set_xticks(range(len(meths)), [NAME.get(m, m) for m in meths], fontsize=9)
ax.set_xlim(-0.6, len(meths) - 0.4); ax.grid(axis='x', visible=False)
ax.set_ylabel(r'$|\Delta J|$ per step in M (cm$^{-1}$)')
ax.set_title('(b) Change of J with each increase of M, every method, thresh = %g' % TH,
             loc='left', color=INK)
h2, l2 = ax.get_legend_handles_labels()
fig.legend(h + h2, l + l2, loc='lower center', ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.03))
fig.suptitle(r'Cr$_2$ (32e, 38o) def2-SVP: saturation of $J$ with M  (TPSCI, $\delta=3$, thresh = %g, %s;' % (TH, FOI)
             + r'  $H=-2J\,\mathbf{S}_A\cdot\mathbf{S}_B$)', color=INK, fontsize=12, x=0.01, ha='left', y=0.95)
fig.savefig(out, dpi=200, bbox_inches='tight'); print('wrote', out)
