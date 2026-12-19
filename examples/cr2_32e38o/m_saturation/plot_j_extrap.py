"""Cr2 (32e,38o) def2-SVP: J extrapolated to thresh -> 0 (linear in thresh) and then to M -> inf (linear in 1/M).

  python plot_j_extrap.py status.txt [out.png]       # status.txt = output of bigred/status.sh

J / cm-1 for H = -2J SA.SB. The thresh fit uses the three tightest thresholds; the M fit uses M = 50, 75
(solid) and M = 25, 50, 75 (dotted). M = 10 is shown but not fitted.
"""
import os
import re, sys, json
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

def read_status(path, root=os.environ.get('STATUS_ROOT', 'scan_f100')):   # STATUS_ROOT=scan_foi1e-6 for the fixed-foi scan
    data, M, inside = {}, None, False
    for line in open(path):
        s = line.strip()
        if s.startswith('################'):
            inside = s.rstrip('/').endswith(root); continue
        if not inside: continue
        m = re.match(r'== M(\d+)$', s)
        if m: M = int(m.group(1)); continue
        if s.startswith('== '): M = None; continue
        if M is None: continue
        m = re.match(r'(t\d\d) eps (\S+) ncfg\s+(\d+)\s+J\(var\)\s+(\S+)\s+J\(\+PT2\)\s+(\S+)', s)
        if m:
            data.setdefault(M, {}).setdefault(m.group(1), {}).update(
                th=float(m.group(2)), n=int(m.group(3)), var=float(m.group(4)), PT2=float(m.group(5)))
            continue
        m = re.match(r'(t\d\d) PDFT J: (.*?)\s*(\(range.*)?$', s)
        if m:
            w = m.group(2).split()
            data.setdefault(M, {}).setdefault(m.group(1), {}).update({w[i]: float(w[i + 1]) for i in range(0, len(w), 2)})
    return data

data = read_status(sys.argv[1] if len(sys.argv) > 1 else 'status.txt')
out = sys.argv[2] if len(sys.argv) > 2 else 'cr2_J_extrap.png'
# M values with all four thresholds and PDFT at each
Ms = [M for M in sorted(data) if len(data[M]) >= 4 and all('tPBE' in v for v in data[M].values())]
tags = sorted(data[Ms[0]])
funcs = [k for k in data[Ms[0]][tags[0]] if k not in ('th', 'n', 'var', 'PT2')]
meths = ['var', 'PT2'] + funcs
th = np.array([data[Ms[0]][t]['th'] for t in tags])
NFIT = 3                                                   # tightest thresholds in the fit

J0, fit = {}, {}                                           # J(thresh -> 0)[method][M], line coefficients
for m in meths:
    J0[m], fit[m] = {}, {}
    for M in Ms:
        y = np.array([data[M][t][m] for t in tags])
        p = np.polyfit(th[-NFIT:], y[-NFIT:], 1); fit[m][M] = p; J0[m][M] = p[1]
def m_inf(m, use):
    x = np.array([1 / M for M in use]); y = np.array([J0[m][M] for M in use]); return np.polyfit(x, y, 1)
Jinf = {m: {'50,75': m_inf(m, [50, 75])[1], '25,50,75': m_inf(m, [25, 50, 75])[1]} for m in meths}

INK, INK2, GRID, BAND = '#191919', '#666666', '#e6e6e6', '#e3e3e3'
SHOW = ['var', 'PT2', 'tPBE', 'ftPBE', 'tPBE0', 'MC23']
STY = {'var': dict(color=INK, ls='--', mfc='white', marker='s'), 'PT2': dict(color=INK, ls='-', marker='s'),
       'tPBE': dict(color='#257de0', marker='o'), 'ftPBE': dict(color='#f47230', marker='o'),
       'tPBE0': dict(color='#00b894', marker='o'), 'MC23': dict(color='#ee7fac', marker='o')}
LAB = {'var': 'TPSCI (variational)', 'PT2': 'TPSCI + PT2'}
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                     'grid.color': GRID, 'grid.linewidth': 0.8, 'axes.axisbelow': True})
fig = plt.figure(figsize=(13, 10.5))
gs = GridSpec(2, len(Ms), figure=fig, height_ratios=[1, 1.25], hspace=0.32, wspace=0.08)
ylim = (min(min(J0[m].values()) for m in meths) - 1.5, max(max(J0[m].values()) for m in meths) + 1.0)
for k, M in enumerate(Ms):
    ax = fig.add_subplot(gs[0, k])
    ax.fill_between(np.r_[0, th], [J0_min := min(J0[f][M] for f in funcs)] + [min(data[M][t][f] for f in funcs) for t in tags],
                    [max(J0[f][M] for f in funcs)] + [max(data[M][t][f] for f in funcs) for t in tags], color=BAND, lw=0)
    for m in SHOW:
        s = STY[m]; xx = np.linspace(0, th[-NFIT:].max(), 20)
        ax.plot(xx * 1e4, np.polyval(fit[m][M], xx), ':', color=s['color'], lw=1.3)
        ax.plot(th * 1e4, [data[M][t][m] for t in tags], ls=s.get('ls', '-'), marker=s['marker'], color=s['color'],
                mfc=s.get('mfc', s['color']), mec='white' if 'mfc' not in s else s['color'], ms=6, mew=1.2, lw=1.8)
        ax.plot(0, J0[m][M], marker='D', color=s['color'], mfc=s.get('mfc', s['color']), mec=s['color'], ms=6)
    ax.set_xlim(-0.6, 10.6); ax.set_ylim(*ylim); ax.set_xticks([0, 4, 6, 8, 10])
    ax.set_xlabel(r'thresh ($10^{-4}$)'); ax.set_title(f'(a{k + 1}) M = {M}', loc='left', color=INK)
    if k: ax.tick_params(labelleft=False)
    else: ax.set_ylabel(r'$J$ (cm$^{-1}$)')
# J(thresh -> 0) against 1/M
ax = fig.add_subplot(gs[1, :])
Mb = [M for M in Ms if M >= 25]                            # M = 10 is not fitted and is left out of (b)
x = np.array([1 / M for M in Mb])
ax.fill_between(x, [min(J0[f][M] for f in funcs) for M in Mb], [max(J0[f][M] for f in funcs) for M in Mb],
                color=BAND, lw=0, label='TPSCI-PDFT, range of 12 functionals')
for m in SHOW:
    s = STY[m]
    p2, p3 = m_inf(m, [50, 75]), m_inf(m, [25, 50, 75]); xx = np.linspace(0, 1 / 50, 20)
    ax.plot(xx, np.polyval(p2, xx), '-', color=s['color'], lw=1.3, alpha=0.8)
    ax.plot(np.linspace(0, 1 / 25, 20), np.polyval(p3, np.linspace(0, 1 / 25, 20)), ':', color=s['color'], lw=1.3)
    ax.plot(x, [J0[m][M] for M in Mb], ls='none', marker=s['marker'], color=s['color'], mfc=s.get('mfc', s['color']),
            mec='white' if 'mfc' not in s else s['color'], ms=8, mew=1.4, label=LAB.get(m, f'TPSCI-PDFT {m}'))
    ax.plot(0, p2[1], marker='D', color=s['color'], mfc=s.get('mfc', s['color']), mec=s['color'], ms=7)
    ax.annotate(f'{p2[1]:.1f}', (0, p2[1]), xytext=(-9, {'var': 7, 'ftPBE': 6, 'tPBE': -6}.get(m, 0)), textcoords='offset points', ha='right', va='center',
                fontsize=9, color=INK)
ax.set_xticks([0] + list(x), ['∞'] + [str(M) for M in Mb]); ax.set_xlim(-0.006, 1 / Mb[0] + 0.002)
ax.set_xlabel('M (axis linear in 1/M)'); ax.set_ylabel(r'$J$(thresh $\to$ 0) (cm$^{-1}$)')
ax.set_title('(b) thresh-extrapolated J against 1/M;  solid: fit to M = 50, 75;  dotted: fit to M = 25, 50, 75',
             loc='left', color=INK)
ax.legend(frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=4)
fig.suptitle(r'Cr$_2$ (32e, 38o) def2-SVP, $H=-2J\,\mathbf{S}_A\cdot\mathbf{S}_B$ (experiment $-66$ cm$^{-1}$): '
             f'linear fits to the {NFIT} tightest thresholds, then in 1/M', color=INK, fontsize=12, x=0.01, ha='left', y=0.95)
fig.savefig(out, dpi=200, bbox_inches='tight')
json.dump({'J_thresh0': J0, 'J_inf': Jinf}, open(out.rsplit('.', 1)[0] + '.json', 'w'), indent=1)
print('wrote', out)
