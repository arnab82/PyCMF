"""Cr2 SVP: S = 0 energy relative to cMF versus M, one panel per method, shared y axis.
Wavefunction methods: E - E(cMF reference). PDFT: E(TPSCI-PDFT or PT1-cMF-PDFT) - E(cMF-PDFT), the same functional
on the RDMs of the spin-coupled cMF reference (pdft_cmf_ref.json, from cmf_ref_rdms.jl + tpsci_pdft.py)."""
import json, glob, os, re
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
os.chdir(os.path.dirname(os.path.abspath(__file__)))
D = {json.load(open(f))["M"]: json.load(open(f)) for f in glob.glob("pdft_M*_t02.json")}
P = {json.load(open(f))["M"]: json.load(open(f)) for f in glob.glob("pdft_PT1_M*.json")}
C = json.load(open("pdft_cmf_ref.json"))
Ms = sorted(D)
S, PT1 = {}, {}
for f in glob.glob("tpsci_M*_summary.txt"):
    for line in open(f):
        if line.startswith("t02"):
            e = float(re.findall(r"-?\d+\.\d+", line.split(" E ")[1])[0]); e2 = float(re.findall(r"-?\d+\.\d+", line.split(" E2 ")[1])[0])
            if e2: S[int(re.search(r"M(\d+)", f).group(1))] = e + e2
for f in glob.glob("pt1_M*_summary.txt"):
    t = open(f).read(); PT1[int(re.search(r"PT1 M (\d+)", t).group(1))] = float(re.findall(r"-?\d+\.\d+", t.split("Erdm")[1])[3])
ecmf = C["e_tpsci"]["0.0"]
FUN = ["tLDA","ftLDA","tPBE","ftPBE","tBLYP","ftBLYP","trevPBE","ftrevPBE","tOPBE","tM06L","tPBE0","MC23"]
panels = [("TPSCI var", {m: D[m]["e_tpsci"]["0.0"] for m in Ms}, ecmf, None),
          ("TPSCI + PT2", S, ecmf, None), ("PT1-cMF <H>", PT1, ecmf, None)]
panels += [(fn, {m: D[m]["e_pdft_"+fn]["0.0"] for m in Ms}, C["e_pdft_"+fn]["0.0"],
            {m: P[m]["e_pdft_"+fn]["0.0"] for m in sorted(P)}) for fn in FUN]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9.5,"axes.edgecolor":INK2,"xtick.color":INK2,"ytick.color":INK2,
                     "axes.spines.top":False,"axes.spines.right":False})
fig, axs = plt.subplots(3, 5, sharex=True, sharey=True, figsize=(14, 8), constrained_layout=True)
lo = 0
for ax, (name, d, ref, pt) in zip(axs.flat, panels):
    xs = sorted(d); ys = [(d[m] - ref) * 1000 for m in xs]; lo = min(lo, *ys)
    if pt:
        px = sorted(pt); py = [(pt[m] - ref) * 1000 for m in px]; lo = min(lo, *py)
        ax.plot(px, py, color="#6a4ce2", lw=1.6, ls="--", marker="P", ms=6, mec="white", label="PT1-cMF-PDFT")
    ax.plot(xs, ys, color="#191919" if pt is None else "#ee7fac", lw=2, marker="o", ms=6, mec="white",
            label="TPSCI-PDFT" if pt else name)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_title(name, loc="left", fontsize=10.5, color=INK, fontweight="bold")
    ax.annotate(f"{ys[-1]:+.1f}", (xs[-1], ys[-1]), xytext=(0, -13), textcoords="offset points", ha="center", fontsize=9, color=INK)
    ax.grid(axis="y", color=GRID); ax.set_axisbelow(True); ax.set_xticks(Ms); ax.set_xlim(2, 83)
for ax in axs[-1]: ax.set_xlabel("M")
for ax in axs[:, 0]: ax.set_ylabel("E − E(cMF) / mEh")
axs.flat[0].set_ylim(lo * 1.1 - 1, 3)
h, l = axs.flat[3].get_legend_handles_labels()
fig.legend(h[::-1], l[::-1], loc="upper right", frameon=False, ncol=2, bbox_to_anchor=(1, 1.06))
fig.suptitle("Cr2 (32e,38o) / def2-SVP, S = 0: energy relative to cMF versus M  (0 = cMF; for PDFT, the same functional on the cMF RDMs)",
             x=0.01, ha="left", fontsize=11.5, color=INK, y=1.04)
fig.savefig("energy_vs_cmf.png", dpi=200, bbox_inches="tight")
print("cMF", ecmf); [print(f"{fn:9s} cMF-PDFT {C['e_pdft_'+fn]['0.0']:.6f}  M75 TPSCI-PDFT - cMF-PDFT {(D[75]['e_pdft_'+fn]['0.0']-C['e_pdft_'+fn]['0.0'])*1000:+.2f} mEh") for fn in FUN]
