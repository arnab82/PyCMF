"""Single-ion D of Cr from the Cr-Ga fragment with every spin-free diagonal of the study, same TPSCI spin-orbit
couplings: TPSCI, TPSCI+PT2, TPSCI-PDFT (each functional), and any extra per-root energy files (PT1-cMF, cMF-QDPT2).

    python3 crga_diagonals.py ../crga_svp/EXC_M25_R18 [extra.json:key ...]

The run directory holds soc_dens_t00.npz, rdms_t00.npz (e2a) and rdms_t00_pdft_roots.json; SOMF integrals in
../crga_svp/somf_cmf_amfi.npz. Prints D, E, g of the ground quartet for each diagonal (experiment D_loc = +0.80 cm-1
from the dimer's multiplet D's, exp_zfs.md) and the spin-free 4T2, 2E energies the diagonal gives.
"""
import json, os, subprocess, sys
here = os.path.dirname(os.path.abspath(__file__))
run = sys.argv[1]
somf = os.path.join(run, "..", "somf_cmf_amfi.npz")
dens = os.path.join(run, "soc_dens_t00.npz")
pdft = os.path.join(run, "rdms_t00_pdft_roots.json")
jobs = [("TPSCI", []), ("TPSCI+PT2", ["--pt2", os.path.join(run, "rdms_t00.npz")])]
if os.path.isfile(pdft):
    for k in json.load(open(pdft)):
        if k.startswith("e_pdft_"):
            jobs.append(("TPSCI-PDFT " + k[7:], ["--energies", pdft, "--key", k]))
for extra in sys.argv[2:]:
    f, k = extra.rsplit(":", 1)
    jobs.append((os.path.basename(f) + ":" + k, ["--energies", f, "--key", k]))
print("| diagonal | D (cm-1) | E | g_perp, g_par | 4T2 (cm-1) | 2E (cm-1) |\n|---|---|---|---|---|---|")
for name, opt in jobs:
    out = os.path.join(run, "si_" + name.replace(" ", "_").replace("+", "p").replace(":", "_") + ".json")
    r = subprocess.run([sys.executable, os.path.join(here, "tpsci_si_soc.py"), dens, somf, "--out", out] + opt,
                       capture_output=True, text=True)
    if r.returncode:
        print(f"| {name} | failed: {r.stderr.strip().splitlines()[-1] if r.stderr else r.stdout[-200:]} |")
        continue
    o = json.load(open(out))
    gs = o["multiplets"][sorted(o["multiplets"], key=lambda i: o["e_sf_cm"][int(i)])[0]]
    e, S = o["e_sf_cm"], o["spins"]
    q = sorted(x for x, s in zip(e, S) if s == 1.5 and x > 1)
    d = sorted(x for x, s in zip(e, S) if s == 0.5)
    g = sorted(gs["g"])
    print(f"| {name} | {gs['D']:+.3f} | {gs['E']:.3f} | {g[0]:.4f}, {g[-1]:.4f} | "
          f"{q[0] if q else float('nan'):.0f} | {d[0] if d else float('nan'):.0f} |")
