"""Cr2 SVP: change of the S = 0 energy with M, one small panel per method, shared y axis (mEh from M = 10)."""
import json, glob, os, re
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
os.chdir(os.path.dirname(os.path.abspath(__file__)))
D = {json.load(open(f))["M"]: json.load(open(f)) for f in glob.glob("pdft_M*_t02.json")}
P = {json.load(open(f))["M"]: json.load(open(f)) for f in glob.glob("pdft_PT1_M*.json")}
Ms = sorted(D)
S = {}
for f in glob.glob("tpsci_M*_summary.txt"):
    for line in open(f):
        if line.startswith("t02"):
            e = float(re.findall(r"-?\d+\.\d+", line.split(" E ")[1])[0]); e2 = float(re.findall(r"-?\d+\.\d+", line.split(" E2 ")[1])[0])
            if e2: S[int(re.search(r"M(\d+)", f).group(1))] = e + e2
PT1 = {}
for f in glob.glob("pt1_M*_summary.txt"):
    t = open(f).read(); PT1[int(re.search(r"PT1 M (\d+)", t).group(1))] = float(re.findall(r"-?\d+\.\d+", t.split("Erdm")[1])[3])
FUN = ["tLDA","ftLDA","tPBE","ftPBE","tBLYP","ftBLYP","trevPBE","ftrevPBE","tOPBE","tM06L","tPBE0","MC23"]
panels = [("TPSCI var", {m: D[m]["e_tpsci"]["0.0"] for m in Ms}, "#191919"),
          ("TPSCI + PT2", S, "#191919"), ("PT1-cMF <H>", PT1, "#191919")]
panels += [(fn, {m: D[m]["e_pdft_"+fn]["0.0"] for m in Ms}, "#ee7fac") for fn in FUN]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9.5,"axes.edgecolor":INK2,"xtick.color":INK2,"ytick.color":INK2,
                     "axes.spines.top":False,"axes.spines.right":False})
fig, axs = plt.subplots(3, 5, sharex=True, sharey=True, figsize=(14, 8), constrained_layout=True)
for ax, (name, d, col) in zip(axs.flat, panels):
    xs = sorted(d); ys = [(d[m] - d[10]) * 1000 for m in xs]
    pt = {m: (P[m]["e_pdft_"+name]["0.0"] - P[10]["e_pdft_"+name]["0.0"]) * 1000 for m in sorted(P)} if name in FUN else {}
    if pt: ax.plot(list(pt), list(pt.values()), color="#6a4ce2", lw=1.6, ls="--", marker="P", ms=6, mec="white", label="PT1-cMF-PDFT")
    ax.plot(xs, ys, color=col, lw=2, marker="o", ms=6, mec="white", label="TPSCI-PDFT" if name in FUN else name)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_title(name, loc="left", fontsize=10.5, color=INK, fontweight="bold")
    ax.annotate(f"{ys[-1]:+.1f}", (xs[-1], ys[-1]), xytext=(0, -13), textcoords="offset points", ha="center", fontsize=9, color=INK)
    ax.grid(axis="y", color=GRID); ax.set_axisbelow(True); ax.set_xticks(Ms); ax.set_xlim(2, 83)
for ax in axs[-1]: ax.set_xlabel("M")
for ax in axs[:, 0]: ax.set_ylabel("E(M) − E(M=10) / mEh")
axs.flat[0].set_ylim(-17.5, 3)
h, l = axs.flat[3].get_legend_handles_labels()
fig.legend(h[::-1], l[::-1], loc="upper right", frameon=False, ncol=2, bbox_to_anchor=(1, 1.06))
fig.suptitle("Cr2 (32e,38o) / def2-SVP: how the S = 0 energy changes with M (same y scale in every panel; number = change at the last M)",
             x=0.01, ha="left", fontsize=11.5, color=INK, y=1.04)
fig.savefig("energy_change_vs_M.png", dpi=200, bbox_inches="tight")
