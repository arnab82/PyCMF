import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
H2CM = 219474.6313705
rows = [l.split() for l in open('data.txt')]
Ms = ['M10', 'M25', 'M50', 'M75']
col = {'M10': '#257de0', 'M25': '#f47230', 'M50': '#00b894', 'M75': '#c98a00'}
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
S = np.arange(4); x = -S*(S+1)
def fitJ(e): return np.linalg.lstsq(np.vstack([np.ones(4), x]).T, e, rcond=None)[0][1]*H2CM
D = {}
for M in Ms:
    r = [q for q in rows if q[0] == M]
    E = np.array([[float(v) for v in q[4:8]] for q in r]); E2 = np.array([[float(v) for v in q[8:12]] for q in r])
    D[M] = dict(th=np.array([float(q[2]) for q in r]), n=np.array([int(q[3]) for q in r]), E=E, E2=E2,
                Jv=np.array([fitJ(e) for e in E]), Jp=np.array([fitJ(e) for e in E+E2]))
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8, 'axes.axisbelow': True})
fig, ax = plt.subplots(2, 2, figsize=(11, 8.2))
# (a) J vs number of configurations
a = ax[0, 0]
for M in Ms:
    d = D[M]
    a.plot(d['n'], d['Jp'], '-o', color=col[M], lw=2, ms=7, mec='white', mew=1.5)
    a.plot(d['n'], d['Jv'], '--o', color=col[M], lw=1.5, ms=7, mfc='white', mew=1.5)
    a.annotate(f"M = {M[1:]}", (d['n'][-1], d['Jp'][-1]), xytext=(6, {'M50': 7, 'M75': -7}.get(M, 0)), textcoords='offset points',
               va='center', color=INK, fontsize=9)
a.set_xscale('log'); a.set_xlabel('TPSCI configurations'); a.set_ylabel(r'$J$ (cm$^{-1}$)')
a.set_title('(a) $J$ vs. TPSCI space size', loc='left', color=INK)
a.plot([], [], '-o', color=INK2, label='var + PT2'); a.plot([], [], '--o', color=INK2, mfc='white', label='variational')
a.legend(frameon=False, loc='upper right'); a.set_xlim(right=4e4)
# (b) J_var extrapolated to zero PT2 correction
a = ax[0, 1]
for M in Ms:
    d = D[M]; e2 = -d['E2'][:, 0]*1e3
    p = np.polyfit(e2, d['Jv'], 1); xx = np.linspace(0, e2.max()*1.03, 50)
    a.plot(xx, np.polyval(p, xx), ':', color=col[M], lw=1.5)
    a.plot(e2, d['Jv'], 'o', color=col[M], ms=7, mec='white', mew=1.5, label=f'M = {M[1:]}')
    a.plot(0, p[1], 's', color=col[M], ms=7, mec=INK, mew=0.8)
    a.annotate(f'{p[1]:.1f}', (0, p[1]), xytext=(-8, 0), textcoords='offset points', ha='right', va='center',
               fontsize=9, color=INK)
a.set_xlim(-0.9, 4.6); a.set_xlabel(r'$-E^{(2)}$ of $S=0$ state (m$E_h$)'); a.set_ylabel(r'$J_\mathrm{var}$ (cm$^{-1}$)')
a.set_title('(b) Linear extrapolation of $J_\\mathrm{var}$ to $E^{(2)}\\to 0$', loc='left', color=INK)
a.legend(frameon=False, loc='lower right', ncol=2)
# (c) ground-state energy extrapolation
a = ax[1, 0]; ref = -3344.30
for M in Ms:
    d = D[M]; e2 = -d['E2'][:, 0]*1e3; ev = (d['E'][:, 0]-ref)*1e3
    p = np.polyfit(e2, ev, 1); xx = np.linspace(0, e2.max()*1.03, 50)
    a.plot(xx, np.polyval(p, xx), ':', color=col[M], lw=1.5)
    a.plot(e2, ev, 'o', color=col[M], ms=7, mec='white', mew=1.5, label=f'M = {M[1:]}')
    a.plot(0, p[1], 's', color=col[M], ms=7, mec=INK, mew=0.8)
    a.annotate(f'{p[1]:+.2f}', (0, p[1]), xytext=(-8, 0), textcoords='offset points', ha='right', va='center',
               fontsize=9, color=INK)
a.set_xlim(-1.0, 4.6); a.set_xlabel(r'$-E^{(2)}$ of $S=0$ state (m$E_h$)')
a.set_ylabel(r'$E_\mathrm{var}(S=0) + 3344.30$ (m$E_h$)')
a.set_title('(c) $S=0$ energy vs. PT2 correction', loc='left', color=INK)
a.legend(frameon=False, loc='lower right', ncol=2)
# (d) Lande check at the tightest threshold
a = ax[1, 1]
for M in Ms:
    d = D[M]; e = d['E'][-1]+d['E2'][-1]
    Jg = -np.diff(e)*H2CM/(2*S[1:])
    a.plot(S[1:], Jg, '-o', color=col[M], lw=2, ms=7, mec='white', mew=1.5, label=f'M = {M[1:]}')
a.set_xticks([1, 2, 3], ['0 → 1', '1 → 2', '2 → 3'])
a.set_xlabel(r'spin gap $S-1\to S$  ($J_S = -\Delta E/2S$)'); a.set_ylabel(r'$J_S$ (cm$^{-1}$), var + PT2')
a.set_title('(d) Landé interval check, thresh 4e-4', loc='left', color=INK)
a.legend(frameon=False, loc='center right', ncol=1)
fig.suptitle(r'Cr$_2$ (32e, 38o) TPSCI M-scan, $\delta=3$, thresh_foi = thresh/100;  $H=-2J\,\mathbf{S}_A\cdot\mathbf{S}_B$',
             color=INK, fontsize=12, x=0.01, ha='left')
fig.tight_layout()
fig.savefig('cr2_mscan.png', dpi=200)
print('ok')
