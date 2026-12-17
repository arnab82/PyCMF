"""Cr2 SVP: absolute S = 0 TPSCI-PDFT energy minus the TPSCI variational energy, per functional, for each M."""
import json, glob, os
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
os.chdir(os.path.dirname(os.path.abspath(__file__)))
FUN = ["tLDA","ftLDA","tPBE","ftPBE","tBLYP","ftBLYP","trevPBE","ftrevPBE","tOPBE","tM06L","tPBE0","MC23"]
D = {json.load(open(f))["M"]: json.load(open(f)) for f in glob.glob("pdft_M*_t02.json")}
Ms = sorted(D); M = max(Ms); d = D[M]
off = {fn: d["e_pdft_"+fn]["0.0"] - d["e_tpsci"]["0.0"] for fn in FUN}
order = sorted(FUN, key=lambda f: off[f])
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.edgecolor":INK2,"xtick.color":INK2,"ytick.color":INK})
fig, ax = plt.subplots(figsize=(8, 5.2), constrained_layout=True)
y = range(len(order))
ax.barh(list(y), [off[f] for f in order], height=0.6, color=["#f47230" if off[f] > 0 else "#257de0" for f in order])
for i, f in enumerate(order):
    v = off[f]; ax.annotate(f"{v:+.2f}", (v, i), xytext=(4 if v > 0 else -4, 0), textcoords="offset points",
                            ha="left" if v > 0 else "right", va="center", color=INK, fontsize=9)
ax.set_yticks(list(y)); ax.set_yticklabels(order)
ax.axvline(0, color=INK2, lw=1)
ax.set_xlim(-14, 28); ax.grid(axis="x", color=GRID); ax.set_axisbelow(True)
ax.set_xlabel("E(TPSCI-PDFT) − E(TPSCI var)  /  Eh      (S = 0, E(TPSCI var) = %.5f Eh)" % d["e_tpsci"]["0.0"])
spread = max(abs((D[m]["e_pdft_"+f]["0.0"]-D[m]["e_tpsci"]["0.0"]) - off[f]) for m in Ms for f in FUN)
ax.set_title(f"Cr2 def2-SVP, M = {M}: PDFT total energy relative to TPSCI\n"
             f"(same offsets within {spread*1000:.0f} mEh for M = {', '.join(map(str, Ms))}); "
             "orange = above TPSCI, blue = below", loc="left", fontsize=10.5, color=INK)
fig.savefig("pdft_offset_vs_tpsci.png", dpi=200)
for f in order: print(f"{f:10s} {off[f]:+8.3f}")
print("max change of offset across M: %.1f mEh" % (spread*1000))
