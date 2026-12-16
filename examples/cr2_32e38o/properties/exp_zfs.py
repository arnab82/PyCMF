"""Phase 0: what the measured multiplet ZFS of [Cr2(OH)3(tmtacn)2]3+ say about the single-ion D and the pair
(dipolar + anisotropic exchange) D_AB, in the strong-exchange projection of spin_model.py:

    D_S = a_S D_loc + b_S D_AB,   S = 1: (-2.4, 5.1), S = 2: (0, 1.5), S = 3: (0.4, 0.9)

Data: Kremer, Inorg. Chem. 24, 887 (1985), single-crystal X/Q-band EPR: |D1| = 2.28, |D2| = 0.08, |D3| = 0.23 cm-1;
Riesen & Gudel, CPL 1984: D1 = -2.25 cm-1 (sign from the optical/Zeeman data). The signs of D2, D3 are enumerated.
Cr-Cr = 2.6416 A (the geometry of rohf.chk).

    python3 exp_zfs.py
"""
import itertools
import numpy as np
import spin_model as sm

coef = sm.projection_coefficients()
print("projection coefficients D_S = a D_loc + b D_AB:")
for S, (a, b) in coef.items():
    print(f"  S = {S:.0f}: a = {a:+.4f}, b = {b:+.4f}")

r = 2.6416
ddip = sm.dipolar_dab(r)
print(f"\npoint-dipole D_AB (g = 2, r = {r} A) = {ddip:+.4f} cm-1; its D_S: "
      + ", ".join(f"S={S:.0f}: {b * ddip:+.4f}" for S, (a, b) in coef.items()))

A = np.array([coef[S] for S in (1.0, 2.0, 3.0)])
mag = np.array([2.28, 0.08, 0.23])
print("\nleast-squares D_loc, D_AB for each sign choice (D1 < 0 fixed), cm-1:")
print("| sign D2 | sign D3 | D_loc | D_AB | D_AB - D_dip (exchange) | D1, D2, D3 fitted | rms |")
print("|---|---|---|---|---|---|---|")
for s2, s3 in itertools.product((1, -1), repeat=2):
    d = mag * np.array([-1, s2, s3])
    p, *_ = np.linalg.lstsq(A, d, rcond=None)
    fit = A @ p
    rms = np.sqrt(np.mean((fit - d) ** 2))
    print(f"| {s2:+d} | {s3:+d} | {p[0]:+.3f} | {p[1]:+.4f} | {p[1] - ddip:+.4f} | "
          + ", ".join(f"{x:+.3f}" for x in fit) + f" | {rms:.3f} |")
