"""Cr2 (32e,38o)/def2-SVP: S = 0 ground-state energy and J versus M, every method.
Reads tpsci_M*_summary.txt, pt1_M*_summary.txt, pdft_M*_t02.json, pdft_PT1_M*.json,
pdft_summary.csv from this folder. Missing points (not yet computed) are skipped."""
import glob, json, re, os, csv
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = os.path.dirname(os.path.abspath(__file__))
os.chdir(here)
EH2MEH = 1000.0
FUN = ["tLDA","ftLDA","tPBE","ftPBE","tBLYP","ftBLYP","trevPBE","ftrevPBE","tOPBE","tM06L","tPBE0","MC23"]

def floats(s):  # "-3344.29-3344.28" -> list
    return [float(x) for x in re.findall(r"-?\d+\.\d+", s)]

E = {k: {} for k in ["var","pt2","pt1E2","pt1H","ref"]}
for f in glob.glob("tpsci_M*_summary.txt"):
    for line in open(f):
        if line.startswith("t02"):
            M = int(re.search(r"M(\d+)", f).group(1))
            e = floats(line.split(" E ")[1].split(" E2 ")[0]); e2 = floats(line.split(" E2 ")[1].split(" S2 ")[0])
            E["var"][M] = e[0]
            if e2[0] != 0.0: E["pt2"][M] = e[0] + e2[0]        # last t02 line with PT2 wins
for f in glob.glob("pt1_M*_summary.txt"):
    line = open(f).read()
    M = int(re.search(r"PT1 M (\d+)", line).group(1))
    ref = floats(line.split("Eref")[1].split("E2")[0]); e2 = floats(line.split(" E2 ")[1].split("Erdm")[0])
    rdm = floats(line.split("Erdm")[1].split("Jref")[0])
    # summary order is S = 3,2,1,0 -> S = 0 is last
    E["ref"][M] = ref[-1]; E["pt1E2"][M] = ref[-1] + e2[-1]; E["pt1H"][M] = rdm[-1]

P = {"tpsci": {}, "pt1": {}}                                 # S = 0 PDFT energies per functional
for f in glob.glob("pdft_M*_t02.json") + glob.glob("pdft_PT1_M*.json"):
    d = json.load(open(f)); key = "pt1" if "PT1" in f else "tpsci"
    P[key][d["M"]] = {fn: d["e_pdft_" + fn]["0.0"] for fn in FUN}

J = {k: {} for k in ["var","pt2","tpsci_pdft","pt1E2","pt1H","pt1_pdft"]}
for r in csv.DictReader(open("pdft_summary.csv")):
    M = int(r["M"]); pdft = [float(r["j_pdft_" + fn]) for fn in FUN]
    if "PT1" in r["file"]:
        J["pt1_pdft"][M] = pdft
    else:
        J["var"][M] = float(r["j_tpsci_var"]); J["pt2"][M] = float(r["j_tpsci_pt2"]); J["tpsci_pdft"][M] = pdft
for f in glob.glob("pt1_M*_summary.txt"):
    line = open(f).read(); M = int(re.search(r"PT1 M (\d+)", line).group(1))
    J["pt1E2"][M] = float(re.search(r"Jpt2 (\S+)", line).group(1)); J["pt1H"][M] = float(re.search(r"Jrdm (\S+)", line).group(1))

C = {"var":"#257de0","pt2":"#f47230","pt1E2":"#00b894","pt1H":"#f2a600","tpsci_pdft":"#ee7fac","pt1_pdft":"#6a4ce2"}
MK = {"var":"o","pt2":"s","pt1E2":"^","pt1H":"D","tpsci_pdft":"v","pt1_pdft":"P"}
NAME = {"var":"TPSCI var","pt2":"TPSCI + PT2","pt1E2":"PT1-cMF ref + E2","pt1H":"PT1-cMF <H>",
        "tpsci_pdft":"TPSCI-PDFT","pt1_pdft":"PT1-cMF-PDFT"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.edgecolor":INK2,"axes.labelcolor":INK,
                     "xtick.color":INK2,"ytick.color":INK2,"axes.spines.top":False,"axes.spines.right":False})
Ms = [10,25,50,75]

def line(ax, k, data, label=True):
    xs = sorted(data); ys = [data[m] for m in xs]
    if not xs: return
    ax.plot(xs, ys, color=C[k], lw=2, marker=MK[k], ms=7, mec="white", mew=1.2, label=NAME[k], zorder=3)
    if label: ax.annotate(NAME[k], (xs[-1], ys[-1]), xytext=(8, 0), textcoords="offset points", va="center", color=INK, fontsize=9)

def band(ax, k, data, dy=0):  # functional spread as a band, median line
    xs = sorted(data)
    if not xs: return
    lo = [min(data[m]) for m in xs]; hi = [max(data[m]) for m in xs]; med = [float(np.median(data[m])) for m in xs]
    ax.fill_between(xs, lo, hi, color=C[k], alpha=0.18, lw=0, zorder=1)
    ax.plot(xs, med, color=C[k], lw=2, marker=MK[k], ms=7, mec="white", mew=1.2, label=NAME[k] + " (median, band = 12 functionals)", zorder=3)
    ax.annotate(NAME[k], (xs[-1], med[-1]), xytext=(8, dy), textcoords="offset points", va="center", color=INK, fontsize=9)

fig, axs = plt.subplots(1, 3, figsize=(16, 5.2), constrained_layout=True)

# (a) absolute wavefunction energies, mEh relative to the cMF reference
ax = axs[0]; ref = E["ref"][min(E["ref"])]
for k in ["var","pt2","pt1E2","pt1H"]:
    line(ax, k, {m: (e - ref) * EH2MEH for m, e in E[k].items()})
ax.axhline(0, color=INK2, lw=1, ls="--"); ax.annotate("cMF reference", (10, 0), xytext=(0, 4), textcoords="offset points", color=INK2, fontsize=9)
ax.set_title("(a) Wavefunction energy, S = 0", loc="left", color=INK, fontsize=11, fontweight="bold")
ax.set_ylabel("E − E(cMF)  /  mEh   (E(cMF) = %.5f Eh)" % ref)

# (b) PDFT energies, change from M = 10 per functional (absolute PDFT energies differ by functional)
ax = axs[1]
for k, src in [("tpsci_pdft", P["tpsci"]), ("pt1_pdft", P["pt1"])]:
    if 10 in src:
        band(ax, k, {m: [(src[m][fn] - src[10][fn]) * EH2MEH for fn in FUN] for m in src})
for k in ["var"]:
    line(ax, k, {m: (e - E[k][10]) * EH2MEH for m, e in E[k].items()})
ax.axhline(0, color=INK2, lw=1, ls="--")
ax.set_title("(b) PDFT energy change from M = 10, S = 0", loc="left", color=INK, fontsize=11, fontweight="bold")
ax.set_ylabel("E(M) − E(M = 10)  /  mEh")

# (c) J
ax = axs[2]
for k in ["var","pt2","pt1E2","pt1H"]: line(ax, k, J[k])
band(ax, "tpsci_pdft", J["tpsci_pdft"]); band(ax, "pt1_pdft", J["pt1_pdft"], dy=-14)
ax.set_title("(c) J  (H = −2J S_A·S_B; experiment −66)", loc="left", color=INK, fontsize=11, fontweight="bold")
ax.set_ylabel("J  /  cm⁻¹")

for ax in axs:
    ax.set_xticks(Ms); ax.set_xlim(5, 95); ax.set_xlabel("M (cluster states per cluster)")
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
h, l = axs[2].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.09), fontsize=9)
fig.suptitle("Cr2 (32e,38o) / def2-SVP, TPSCI threshold 6×10⁻⁴: energy and J versus M", x=0.01, ha="left", fontsize=12, color=INK)
fig.savefig("energy_vs_M.png", dpi=200, bbox_inches="tight")
for k in E: print(k, {m: round(v, 6) for m, v in sorted(E[k].items())})
