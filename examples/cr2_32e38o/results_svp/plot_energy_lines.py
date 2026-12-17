"""Cr2 SVP: absolute S = 0 energy versus M, every TPSCI-PDFT functional plus TPSCI var and TPSCI+PT2.
Broken y axis: LDA sits ~23 Eh above TPSCI, the GGAs/hybrids 5-10 Eh below."""
import json, glob, os, re
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
os.chdir(os.path.dirname(os.path.abspath(__file__)))
D = {json.load(open(f))["M"]: json.load(open(f)) for f in glob.glob("pdft_M*_t02.json")}
Ms = sorted(D)
pt2 = {}
for f in glob.glob("tpsci_M*_summary.txt"):
    for line in open(f):
        if line.startswith("t02"):
            e = float(re.findall(r"-?\d+\.\d+", line.split(" E ")[1])[0]); e2 = float(re.findall(r"-?\d+\.\d+", line.split(" E2 ")[1])[0])
            if e2: pt2[int(re.search(r"M(\d+)", f).group(1))] = e + e2
FAM = [("LDA","#257de0"),("PBE","#f47230"),("BLYP","#00b894"),("revPBE","#f2a600"),
       ("OPBE","#ee7fac"),("M06L","#008a17"),("PBE0","#6a4ce2"),("MC23","#ec4647")]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.edgecolor":INK2,"xtick.color":INK2,"ytick.color":INK2})
fig, (top, bot) = plt.subplots(2, 1, sharex=True, figsize=(9, 8), height_ratios=[1, 3.2])
fig.subplots_adjust(hspace=0.06, right=0.72, left=0.12, top=0.92, bottom=0.09)
def series(ax, key, label, color, ls="-", mk="o"):
    xs = [m for m in Ms if key in D[m]]
    ax.plot(xs, [D[m][key]["0.0"] for m in xs], color=color, ls=ls, lw=2, marker=mk, ms=6, mec="white", mew=1, label=label)
for fam, col in FAM:
    for pre, ls, mk in [("t", "-", "o"), ("ft", "--", "s")]:
        key = f"e_pdft_{fam}" if fam == "MC23" else f"e_pdft_{pre}{fam}"
        if fam in ("MC23",) and pre == "ft": continue
        if key not in D[Ms[0]]: continue
        name = fam if fam == "MC23" else pre + fam
        series(top if fam == "LDA" else bot, key, name, col, ls, mk)
series(bot, "e_tpsci", "TPSCI var", INK, "-", "D")
xs = sorted(pt2); bot.plot(xs, [pt2[m] for m in xs], color=INK2, ls=":", lw=2, marker="^", ms=6, mec="white", label="TPSCI + PT2")
top.set_ylim(-3321.8, -3320.3); bot.set_ylim(-3354.4, -3343.6)
for ax in (top, bot):
    ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
top.spines["bottom"].set_visible(False); top.tick_params(bottom=False)
kw = dict(color=INK2, clip_on=False, lw=1)          # break marks
top.plot([-0.012, 0.012], [-0.03, 0.03], transform=top.transAxes, **kw)
bot.plot([-0.012, 0.012], [0.99, 1.01], transform=bot.transAxes, **kw)
bot.set_xticks(Ms); bot.set_xlabel("M (cluster states per cluster)")
fig.supylabel("E(S = 0)  /  Eh", color=INK)
fig.suptitle("Cr2 (32e,38o) / def2-SVP: S = 0 total energy versus M\n"
             "TPSCI-PDFT per functional (solid = translated, dashed = fully translated); y axis broken", x=0.12, ha="left", fontsize=11, color=INK)
h1, l1 = top.get_legend_handles_labels(); h2, l2 = bot.get_legend_handles_labels()
fig.legend(h1 + h2, l1 + l2, loc="center left", bbox_to_anchor=(0.73, 0.5), frameon=False)
fig.savefig("energy_lines_vs_M.png", dpi=200)
