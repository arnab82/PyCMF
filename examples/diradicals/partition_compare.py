"""
Partition controls: for each molecule, the adiabatic-gap error of TPSCI and TPSCI-PDFT against M with the strong
correlation (the radical pair) placed three ways, in the same orbitals and active space, so the exact references are
identical: together (the pair in one 2-orbital cluster), split (each radical orbital its own 1-orbital cluster), and
halves (two 4-orbital clusters, each one radical orbital + 3 ring pi). In the first two the radical clusters are complete
at any M and only the 6-orbital ring cluster is truncated; in halves M truncates the clusters that hold the pair.

    python partition_compare.py out.png   (run from the directory that holds mxyl/, obz/, mbz/, pbz/)

M_0.5 = the smallest M of the scan after which the error stays at or below 0.5 kcal/mol. Writes out.png and out.json.
"""
import json, os, sys
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HA2KCAL = 627.5094740631
THR, TOL = 1e-5, 0.5
FUNCS = ['tLDA', 'ftLDA', 'tPBE', 'ftPBE', 'tBLYP', 'ftBLYP', 'trevPBE', 'ftrevPBE', 'tOPBE', 'tM06L', 'tPBE0', 'MC23']
PARTS = ('together', 'split', 'radicals', 'halves')
PLABEL = {'radicals': 'radical centres exact (1-orbital clusters)', 'together': 'pair in one cluster', 'split': 'pair split, exact clusters', 'halves': 'pair in truncated halves'}
# molecule: {partition: (T dir, S dir)}
SETS = {'m-xylylene': {'together': ('mxyl/tog_T', 'mxyl/tog_S'), 'split': ('mxyl/pi_T_oo', 'mxyl/pi_S_oo')}}
for k, m in (('o-benzyne', 'obz'), ('m-benzyne', 'mbz'), ('p-benzyne', 'pbz')):
    SETS[k] = {'together': (m + '/cl_T_sa', m + '/cl_S_sa'), 'split': (m + '/split_T', m + '/split_S')}
for k, m in (('2,3-pyridyne', 'p23'), ('2,6-pyridyne', 'p26'), ('2,5-pyridyne', 'p25')):  # didehydropyridines
    SETS[k] = {'together': (m + '/cl_T_sa', m + '/cl_S_sa')}                  # split = together, not rerun
for k, m in (('m-xylylene', 'mxyl'), ('o-benzyne', 'obz'), ('m-benzyne', 'mbz'), ('p-benzyne', 'pbz'),
             ('2,3-pyridyne', 'p23'), ('2,6-pyridyne', 'p26'), ('2,5-pyridyne', 'p25')):
    SETS[k]['halves'] = (m + '/halves_T', m + '/halves_S')
# delocalized pi diradicals (dl_cluster.py): sigma/sigma* + central pz in one core cluster, each CH2 pz its own cluster
SETS['TMM'] = {'radicals': ('tmm/cl_T', 'tmm/cl_S')}
SETS['TME (planar)'] = {'radicals': ('tme/cl_T', 'tme/cl_S'), 'halves': ('tme/halves_T', 'tme/halves_S')}
done = lambda d: os.path.exists(os.path.join(d, 'mscan/sel.json'))
SETS = {k: {p: v for p, v in ps.items() if done(v[0]) and done(v[1])} for k, ps in SETS.items()}
SETS = {k: ps for k, ps in SETS.items() if ps}
load = lambda d, f: json.load(open(os.path.join(d, f)))


def errors(dT, dS):
    eT, eS = load(dT, 'exact.json'), load(dS, 'exact.json')
    rows = lambda d: {r['M']: r for r in load(d, 'mscan/sel.json')['rows'] if abs(r['thresh'] - THR) < 1e-3 * THR}
    rT, rS = rows(dT), rows(dS)
    Ms = sorted(m for m in set(rT) & set(rS) if m >= 2)
    ex = {'TPSCI': (eS['casci']['0']['E'] - eT['casci']['1']['E']) * HA2KCAL}
    ex.update({f: (eS['E_pdft'][f]['0'] - eT['E_pdft'][f]['1']) * HA2KCAL for f in FUNCS})
    E = lambda r, f, s: r['E'][s] if f == 'TPSCI' else dict(r['E_pdft'])[f][s]
    err = {f: [abs((E(rS[M], f, 0) - E(rT[M], f, 1)) * HA2KCAL - ex[f]) for M in Ms] for f in ['TPSCI'] + FUNCS}
    return Ms, err, ex


def m_tol(Ms, e):
    ok = [all(x <= TOL for x in e[i:]) for i in range(len(Ms))]
    return next((M for M, o in zip(Ms, ok) if o), None)


res = {}
for mol, parts in SETS.items():
    res[mol] = {}
    for part, (dT, dS) in parts.items():
        Ms, err, ex = errors(dT, dS)
        res[mol][part] = {'M': Ms, 'err': err, 'exact': ex,
                          'M_tol': {f: m_tol(Ms, err[f]) for f in err}}
fmt = lambda m: '%4s' % (m if m is not None else '>100')
print('M at which |error| stays <= %.1f kcal/mol (thresh_cipsi %.0e); errors at M = 2 / 10 / 100' % (TOL, THR))
print('%-11s %-9s %6s %6s %6s %6s   %-24s %-24s' % ('molecule', 'partition', 'TPSCI', 'tPBE', 'tPBE0', 'MC23',
                                                  'TPSCI err', 'tPBE err'))
for mol, r in res.items():
    for part in [q for q in PARTS if q in r]:
        p = r[part]; Ms = p['M']
        at = lambda f: '/'.join('%.2f' % p['err'][f][Ms.index(m)] if m in Ms else '-' for m in (2, 10, 100))
        print('%-11s %-9s %6s %6s %6s %6s   %-24s %-24s' % (mol, part, *(fmt(p['M_tol'][f]) for f in ('TPSCI', 'tPBE', 'tPBE0', 'MC23')),
                                                          at('TPSCI'), at('tPBE')))
out = sys.argv[1] if len(sys.argv) > 1 else 'partition_controls.png'
json.dump(res, open(os.path.splitext(out)[0] + '.json', 'w'), indent=1)

INK, INK2, GRID, MUTED, ACC = '#191919', '#666666', '#e6e6e6', '#9a9a9a', '#257de0'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                     'grid.color': GRID, 'grid.linewidth': 0.8, 'axes.axisbelow': True})
ROWS = ('together', 'halves')                    # split is identical to together (table and json only); the top
TOP = lambda r: 'together' if 'together' in r else 'radicals'   # row shows 'radicals' for TMM and TME
nc = len(res)
fig, ax = plt.subplots(2, nc, figsize=(3.4 * nc, 7.2), sharex=True, sharey=True, squeeze=False)
for j, (mol, r) in enumerate(res.items()):
    for i, part in enumerate((TOP(r), 'halves')):
        a = ax[i, j]
        if part not in r:
            a.text(0.5, 0.5, 'not run', transform=a.transAxes, ha='center', color=INK2); continue
        p = r[part]
        a.plot(p['M'], np.maximum(p['err']['TPSCI'], 1e-2), '-o', color=MUTED, ms=3.5, lw=1.8, label='TPSCI')
        a.plot(p['M'], np.maximum(p['err']['tPBE'], 1e-2), '-o', color=ACC, ms=3.5, lw=2.0, label='TPSCI-PDFT tPBE')
        a.axhline(TOL, color=INK2, ls='--', lw=0.9)
        a.set_xscale('log'); a.set_yscale('log'); a.set_ylim(8e-3, 100)
        a.set_xticks([2, 5, 10, 20, 50, 100], ['2', '5', '10', '20', '50', '100']); a.minorticks_off()
        a.set_title('%s\n%s\nM$_{0.5}$: TPSCI %s, tPBE %s' % (mol, PLABEL[part],
                    *(p['M_tol'][f] or '>100' for f in ('TPSCI', 'tPBE'))), loc='left', fontsize=9.5, color=INK)
        if j == 0:
            a.set_ylabel('|gap − exact| (kcal/mol)')
        if i == 1:
            a.set_xlabel('M')
h, l = ax[0, 0].get_legend_handles_labels()
fig.legend(h + [plt.Line2D([], [], color=INK2, ls='--', lw=0.9)], l + ['0.5 kcal/mol'], loc='lower center', ncol=3,
           frameon=False, bbox_to_anchor=(0.5, 0.0))
fig.suptitle('Top: the radical pair (benzynes, pyridynes) or each radical centre (xylylene, TMM, TME) in exactly solved '
             'clusters; bottom: in clusters that M truncates (4-orbital halves; 7-orbital allyl halves for TME)\n'
             'Same orbitals, active space and exact reference in each column; adiabatic gap, thresh_cipsi %.0e' % THR,
             x=0.01, ha='left', color=INK, fontsize=11)
fig.tight_layout(rect=(0, 0.04, 1, 0.95))
fig.savefig(out, dpi=200); print('wrote', out)
