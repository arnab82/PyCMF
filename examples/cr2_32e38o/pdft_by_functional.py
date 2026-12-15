"""J (cm-1) of every on-top functional against M, from the PDFT json files of queue_svp.sh.

    python3 pdft_by_functional.py svp [--Ms 10 25 50 75] [--out results_svp/pdft_by_functional.md]

Columns: TPSCI-PDFT on svp/M<M>/rdms_t02.npz (6e-4) and PT1-cMF-PDFT on svp/PT1_M<M>/rdms_pt1.npz, for each M found.
"""
import argparse
import json
import os

FUNCS = ['tLDA', 'ftLDA', 'tPBE', 'ftPBE', 'tBLYP', 'ftBLYP', 'trevPBE', 'ftrevPBE', 'tOPBE', 'tM06L', 'tPBE0', 'MC23']


def load(path):
    return json.load(open(path)) if os.path.isfile(path) else None


def table(title, data, Ms, ref_rows):
    have = [M for M in Ms if data[M] is not None]
    if not have:
        return f'### {title}\n\nno results yet\n'
    head = '| functional | ' + ' | '.join(f'M = {M}' for M in have)
    sep = '|---|' + '---|' * len(have)
    if len(have) > 1:
        head += f' | M = {have[-1]} - M = {have[0]}'
        sep += '---|'
    lines = [f'### {title}', '', head + ' |', sep]
    rows = [(name, key) for name, key in ref_rows] + [(f, 'j_pdft_' + f) for f in FUNCS]
    for name, key in rows:
        vals = [data[M].get(key) for M in have]
        cells = ['' if v is None else f'{v:.2f}' for v in vals]
        if len(have) > 1:
            cells.append('' if None in (vals[0], vals[-1]) else f'{vals[-1] - vals[0]:+.2f}')
        lines.append(f'| {name} | ' + ' | '.join(cells) + ' |')
    pd = [[data[M]['j_pdft_' + f] for f in FUNCS if 'j_pdft_' + f in data[M]] for M in have]
    lines.append('| range of the 12 | ' + ' | '.join(f'{min(v):.1f} to {max(v):.1f}' for v in pd)
                 + (' |' if len(have) == 1 else ' | |'))
    return '\n'.join(lines) + '\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dir')
    ap.add_argument('--Ms', type=int, nargs='+', default=[10, 25, 50, 75])
    ap.add_argument('--out')
    a = ap.parse_args()
    tpsci = {M: load(os.path.join(a.dir, f'M{M}', 'rdms_t02_pdft.json')) for M in a.Ms}
    for M in a.Ms:   # TPSCI J from summary.txt: a json written before PT2 was added to the state has no PT2 in it
        f = os.path.join(a.dir, f'M{M}', 'summary.txt')
        if tpsci[M] is not None and os.path.isfile(f):
            for line in open(f):
                w = line.split()
                if w and w[0] == 't02':
                    tpsci[M]['j_tpsci_var'], tpsci[M]['j_tpsci_pt2'] = float(w[w.index('Jvar') + 1]), float(w[w.index('Jpt2') + 1])
    pt1 = {M: load(os.path.join(a.dir, f'PT1_M{M}', 'rdms_pt1_pdft.json')) for M in a.Ms}
    text = ('J / cm-1 for H = -2J SA.SB (experiment -66); the RDM row is <H> of the RDMs with the '
            'density-fitted integrals used by PDFT.\n\n'
            + table('TPSCI-PDFT, threshold 6e-4', tpsci, a.Ms, [('TPSCI var', 'j_tpsci_var'), ('TPSCI + PT2', 'j_tpsci_pt2'),
                                                                 ('RDM energy (DF)', 'j_rdm_df')])
            + '\n' + table('PT1-cMF-PDFT', pt1, a.Ms, [('cMF reference', 'j_tpsci_var'), ('ref + E2', 'j_tpsci_pt2'),
                                                           ('<H> of PT1 RDMs (DF)', 'j_rdm_df')]))
    print(text)
    if a.out:
        open(a.out, 'w').write(text)


if __name__ == '__main__':
    main()
