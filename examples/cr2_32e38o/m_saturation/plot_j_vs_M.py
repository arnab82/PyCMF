"""J of Cr2 (32e,38o) def2-SVP against M: TPSCI, TPSCI+PT2 and TPSCI-PDFT, one panel per selection threshold.

  ./status.sh > status.txt              # on Big Red (examples/cr2_32e38o/bigred)
  python plot_j_vs_M.py status.txt      # reads the scan_f100 block only

J / cm-1 for H = -2J SA.SB.
"""
import os
import re, sys
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

FUNCS = ['tPBE', 'ftPBE', 'tPBE0', 'MC23']           # lines; the grey band spans all 12 functionals

def read_status(path, root=os.environ.get('STATUS_ROOT', 'scan_f100')):   # STATUS_ROOT=scan_foi1e-6 for the fixed-foi scan
    data, M, inside = {}, None, False                 # data[tag][M] = dict(th, n, jv, jp, pdft)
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
            data.setdefault(m.group(1), {}).setdefault(M, {}).update(
                th=float(m.group(2)), n=int(m.group(3)), jv=float(m.group(4)), jp=float(m.group(5)))
            continue
        m = re.match(r'(t\d\d) PDFT J: (.*?)\s*(\(range.*)?$', s)
        if m:
            w = m.group(2).split()
            data.setdefault(m.group(1), {}).setdefault(M, {})['pdft'] = {w[i]: float(w[i + 1]) for i in range(0, len(w), 2)}
    return data

INK, INK2, GRID, BAND = '#191919', '#666666', '#e6e6e6', '#e3e3e3'
FCOL = dict(tPBE='#257de0', ftPBE='#f47230', tPBE0='#00b894', MC23='#ee7fac')
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                     'grid.color': GRID, 'grid.linewidth': 0.8, 'axes.axisbelow': True})

data = read_status(sys.argv[1] if len(sys.argv) > 1 else 'status.txt')
out = sys.argv[2] if len(sys.argv) > 2 else 'cr2_J_vs_M.png'
tags = sorted(data)
allM = sorted({M for t in tags for M in data[t]})
fig, axs = plt.subplots(2, (len(tags) + 1) // 2, figsize=(12, 9), sharex=True, sharey=True)
for ax, t in zip(axs.flat, tags):
    d = data[t]; Ms = np.array(sorted(d)); th = d[Ms[0]]['th']
    pm = [M for M in Ms if 'pdft' in d[M]]
    if pm:
        ax.fill_between(pm, [min(d[M]['pdft'].values()) for M in pm], [max(d[M]['pdft'].values()) for M in pm],
                        color=BAND, lw=0, label='TPSCI-PDFT, range of 12 functionals')
        for f in FUNCS:
            ax.plot(pm, [d[M]['pdft'][f] for M in pm], '-o', color=FCOL[f], lw=2, ms=7, mec='white', mew=1.5,
                    label=f'TPSCI-PDFT {f}')
    ax.plot(Ms, [d[M]['jp'] for M in Ms], '-s', color=INK, lw=2, ms=7, mec='white', mew=1.5, label='TPSCI + PT2')
    ax.plot(Ms, [d[M]['jv'] for M in Ms], '--s', color=INK, lw=1.5, ms=7, mfc='white', mew=1.5, label='TPSCI (variational)')
    ax.set_title(f'thresh = {th:.0e}', loc='left', color=INK)
    nop = [str(M) for M in Ms if 'pdft' not in d[M]]
    if nop:
        ax.annotate(f"M = {', '.join(nop)}: PDFT pending", xy=(0.98, 0.5), xycoords='axes fraction', ha='right',
                    fontsize=9, color=INK2)
for ax in axs.flat:
    ax.set_xticks(allM); ax.tick_params(labelbottom=True)
for ax in axs[-1]: ax.set_xlabel('M (cluster states per Fock sector)')
for ax in axs[:, 0]: ax.set_ylabel(r'$J$ (cm$^{-1}$)')
h, l = axs.flat[0].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.005))
fig.suptitle(r'Cr$_2$ (32e, 38o) def2-SVP TPSCI, $\delta=3$, thresh_foi = thresh/100;  $H=-2J\,\mathbf{S}_A\cdot\mathbf{S}_B$'
             r' (experiment $-66$ cm$^{-1}$)', color=INK, fontsize=12, x=0.01, ha='left')
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.savefig(out, dpi=200, bbox_inches='tight'); print('wrote', out)
