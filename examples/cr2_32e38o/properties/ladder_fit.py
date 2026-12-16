"""Phase 1: spin ladders E(S), S = 0..3, of every method and M of the J study, fitted to
H = -2J SA.SB - j (SA.SB)^2 (spin_model.py), plus the experimental ladder (Riesen & Gudel 1984).

    python3 ladder_fit.py [../results_svp] > ladder_fit.md

Reads the committed summaries (tpsci_M*_summary.txt, pt1_M*_summary.txt) and PDFT json files, so it needs no
data files outside git.
"""
import glob
import json
import os
import re
import sys

import numpy as np

import spin_model as sm

CM = sm.CM_PER_HARTREE
res_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "results_svp")


def floats(s):
    return [float(x) for x in re.findall(r"-?\d+\.\d+", s)]


def tpsci_ladders(M):
    """{method: E(S) in Eh} from the last t02 line with PT2 of tpsci_M{M}_summary.txt."""
    out = {}
    lines = [l for l in open(os.path.join(res_dir, f"tpsci_M{M}_summary.txt")) if l.startswith("t02")]
    for l in lines:
        e = floats(l.split(" E ")[1].split(" E2 ")[0])
        e2 = floats(l.split(" E2 ")[1].split(" S2 ")[0])
        out["TPSCI var"] = np.array(e)
        if any(abs(x) > 0 for x in e2):
            out["TPSCI+PT2"] = np.array(e) + np.array(e2)
    return out


def pt1_ladders(M):
    """The PT1 summary lists the roots in the order S = 3, 2, 1, 0 (the cMF reference is ferromagnetic)."""
    l = open(os.path.join(res_dir, f"pt1_M{M}_summary.txt")).read()
    eref = np.array(floats(l.split("Eref")[1].split("E2")[0]))
    e2 = np.array(floats(l.split(" E2 ")[1].split("Erdm")[0]))
    erdm = np.array(floats(l.split("Erdm")[1].split("Jref")[0]))
    return {"cMF reference": eref[::-1], "PT1-cMF ref+E2": (eref + e2)[::-1], "PT1-cMF <H>": erdm[::-1]}


def pdft_ladders(fname):
    d = json.load(open(fname))
    out = {}
    for k, v in d.items():
        if k.startswith("e_pdft_"):
            out[k[len("e_pdft_"):]] = np.array([v[s] for s in sorted(v, key=float)])
    return out


spins = np.array([0, 1, 2, 3])
rows = []
for M in (10, 25, 50):
    for meth, e in tpsci_ladders(M).items():
        rows.append((M, meth, e))
    for meth, e in pdft_ladders(os.path.join(res_dir, f"pdft_M{M}_t02.json")).items():
        rows.append((M, "TPSCI-PDFT " + meth, e))
    for meth, e in pt1_ladders(M).items():
        rows.append((M, meth, e))
    for meth, e in pdft_ladders(os.path.join(res_dir, f"pdft_PT1_M{M}.json")).items():
        rows.append((M, "PT1-cMF-PDFT " + meth, e))

print("Spin ladders, cm-1, H = -2J SA.SB - j (SA.SB)^2 (experiment: Riesen & Gudel, CPL 1984).")
print("J2: Heisenberg fit of the 4 levels; J, j: 3-parameter fit (J, j, E0; one degree of freedom left);")
print("gaps E(S)-E(S-1); r_S = gap_S / (S gap_1), 1 for a pure Heisenberg ladder; rms of the 3-parameter fit.\n")
print("| M | method | E1-E0 | E2-E1 | E3-E2 | r2 | r3 | J (Heis.) | J | j | j/J | rms |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|")
S, Eexp = sm.ladder(-64.0, 1.6)
exp_rows = [("exp", "optical (Riesen & Gudel 1984): 2J = -128, j = 1.6; E3-E2 predicted", Eexp)]
for M, meth, e in exp_rows + [(M, m, (e - e[0]) * CM) for M, m, e in rows]:
    e = np.asarray(e) - e[0]
    g = np.diff(e)
    r = sm.ladder_ratios(spins, e)
    Jh = sm.fit_ladder(spins, e, biquadratic=False)[0]
    J, j, _, rms, _ = sm.fit_ladder(spins, e)
    print(f"| {M} | {meth} | {g[0]:.1f} | {g[1]:.1f} | {g[2]:.1f} | {r[1]:.4f} | {r[2]:.4f} | {Jh:.2f} | {J:.2f} | "
          f"{j:.3f} | {j / J:.4f} | {rms:.3f} |")
