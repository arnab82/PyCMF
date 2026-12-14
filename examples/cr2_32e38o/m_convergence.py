"""
M convergence of J for the (32e, 38o) Cr2 problem: wavefunction J (TPSCI, TPSCI + PT2, PT1-cMF) against PDFT J
(TPSCI-PDFT, PT1-cMF-PDFT, each functional), from the pdft_summary.csv of tpsci_pdft.py.

    python m_convergence.py svp [--tol 1.0] [--tpsci-file rdms_t01.npz]

For each method: J at every M, the range of J over M, and the saturation M: the smallest M from which J stays within
--tol cm-1 of J at the largest M (every M at or above it). PDFT removes the M dependence if its range over M is
much smaller than that of the wavefunction J it is built on. Writes <dir>/m_convergence.csv.
"""
import argparse, csv, os
from collections import defaultdict

p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0], formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument('dir')
p.add_argument('--tol', type=float, default=1.0, help='cm-1')
p.add_argument('--tpsci-file', default='rdms_t01.npz', help='which threshold of the TPSCI runs to use')
args = p.parse_args()

rows = list(csv.DictReader(open(os.path.join(args.dir, 'pdft_summary.csv'))))
funcs = [c[len('j_pdft_'):] for c in rows[0] if c.startswith('j_pdft_')]
series = defaultdict(dict)                       # method -> {M: J}
for r in rows:
    f, M = r['file'], int(r['M'])
    if os.path.basename(f) == 'rdms_pt1.npz':
        series['PT1 ref+E2'][M] = float(r['j_tpsci_pt2'])
        series['PT1 <H>'][M] = float(r['j_rdm_df'])
        for x in funcs:
            series['PT1-PDFT ' + x][M] = float(r['j_pdft_' + x])
    elif os.path.basename(f) == args.tpsci_file:
        series['TPSCI var'][M] = float(r['j_tpsci_var'])
        series['TPSCI+PT2'][M] = float(r['j_tpsci_pt2'])
        for x in funcs:
            series['TPSCI-PDFT ' + x][M] = float(r['j_pdft_' + x])

Ms = sorted({M for s in series.values() for M in s})


def saturation(s):
    """Smallest M from which J stays within tol of J at the largest M"""
    ms = sorted(s)
    ref = s[ms[-1]]
    sat = ms[-1]
    for M in reversed(ms):
        if abs(s[M] - ref) > args.tol:
            break
        sat = M
    return sat


out = []
print('J (cm-1) against M; range = max - min over M; saturation within %.1f cm-1 of J(M = %d)' % (args.tol, Ms[-1]))
print('%-22s' % 'method' + ''.join('%9s' % ('M=%d' % M) for M in Ms) + '%9s%9s' % ('range', 'sat. M'))
for name, s in series.items():
    vals = [s.get(M) for M in Ms]
    have = [v for v in vals if v is not None]
    rng = max(have) - min(have) if len(have) > 1 else float('nan')
    sat = saturation(s) if len(have) > 1 else None
    print('%-22s' % name + ''.join('%9.2f' % v if v is not None else '%9s' % '-' for v in vals)
          + '%9.2f%9s' % (rng, sat if sat is not None else '-'))
    out.append([name] + ['%.3f' % v if v is not None else '' for v in vals] + ['%.3f' % rng, sat])
with open(os.path.join(args.dir, 'm_convergence.csv'), 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['method'] + ['M%d' % M for M in Ms] + ['range', 'saturation_M'])
    w.writerows(out)
